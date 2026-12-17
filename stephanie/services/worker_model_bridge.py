"""Bridge to the local Worker model runtime.

Primary path (WORKER-ROUTING-03): :meth:`WorkerModelBridge.submit_governed`
submits a Work request with ``execution: {backend: "model", policy: <name>}``
and the caller's data policy. Worker (``C:\\Projects\\worker``) owns provider
selection, free-first routing, the single preferred model and spending
authority (``worker.models.yaml``); this bridge never selects a physical model
for that path. The returned :class:`WorkerModelResult` retains Worker's
observed model identity, provider, policy, cost and usage rather than just the
generated text, and a Worker BLOCKED/failure is raised as a controlled
:class:`WorkerGovernedError` carrying Worker's failure code.

Legacy path (deprecated, kept for compatibility): discovery/probing of free
OpenCode CLI models and local cheapest-paid route selection via
:meth:`WorkerModelBridge.select_route`, :meth:`WorkerModelBridge.select_free_route`
and :meth:`WorkerModelBridge.submit_prompt`. It duplicates routing decisions
Worker now owns; do not use it for new call sites.

Nothing here is invoked at import time.
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from decimal import Decimal
from typing import Any, Iterable, Optional

from stephanie.models.exceptions import ProviderInvocationError
from stephanie.models.model import Model
from stephanie.models.provider import ModelProvider, ProviderHealth
from stephanie.models.request import ModelRequest
from stephanie.models.response import ModelResponse
from stephanie.models.usage import ModelUsage

log = logging.getLogger(__name__)

DEFAULT_WORKER_BASE_URL = "http://127.0.0.1:7317"
FREE_ROUTE_DATA_POLICY = "training_allowed"
# Paid fallback is restricted to a single provider and a hard price cap.
# Deprecated along with local route selection: Worker owns spending policy.
DEFAULT_PAID_PROVIDER = "opencode-go"
DEFAULT_MAX_PRICE_USD_PER_MILLION = 0.40
_ADMISSIBLE_STATUSES = {"OK", "PASSED", "SUCCESS", "SUCCEEDED"}

# Governed submission defaults (WORKER-ROUTING-03).
WORK_REQUEST_SCHEMA = "worker.work-request.v1"
DEFAULT_GOVERNED_POLICY = "default"
# Fail closed: content is private unless the caller explicitly classifies it.
DEFAULT_DATA_POLICY = "private"
GOVERNED_DATA_POLICIES = frozenset({"training_allowed", "private", "local_only"})
_WORK_SUCCESS_STATUSES = frozenset({"AWAITING_ACCEPTANCE", "ACCEPTED"})
_WORK_FAILURE_STATUSES = frozenset({"BLOCKED", "FAILED", "REJECTED"})


class FreeRouteUnavailable(RuntimeError):
    """Raised when no free route is currently admissible (caller should fall back)."""


class NoEligibleRoute(RuntimeError):
    """Raised when neither a free nor a capped paid route is available."""


@dataclass(frozen=True)
class FreeRoute:
    """A model route advertised by Worker's OpenCode model list."""

    id: str
    provider: str = ""
    model: str = ""
    price_usd_per_million: float = 0.0
    data_policy: str = FREE_ROUTE_DATA_POLICY
    tier: str = "free"

    @classmethod
    def from_cli_row(cls, row: dict) -> "FreeRoute":
        is_free = row.get("free") is True
        return cls(
            id=str(row.get("id") or ""),
            provider=str(row.get("provider") or ""),
            model=str(row.get("model") or ""),
            price_usd_per_million=float(row.get("price_usd_per_million") or 0.0),
            data_policy=FREE_ROUTE_DATA_POLICY if is_free else "private",
            tier="free" if is_free else "paid",
        )

    @property
    def is_free(self) -> bool:
        return self.tier == "free"

    @property
    def is_training_allowed(self) -> bool:
        return self.data_policy == FREE_ROUTE_DATA_POLICY


class WorkerGovernedError(ProviderInvocationError):
    """Controlled failure from a governed Worker submission.

    ``code`` is Worker's own failure code when Worker produced one (for
    example ``free_pool_insufficient``, ``data_policy_violation`` or
    ``spending_not_authorized``). It is never replaced by a generic message,
    so a caller can distinguish a policy block from a transport failure.
    """

    def __init__(
        self,
        code: str,
        message: str = "",
        *,
        provider: str = "worker",
        model_id: str = "",
        evidence: Optional[dict] = None,
    ):
        super().__init__(provider, model_id, f"{code}: {message}" if message else code)
        self.code = str(code)
        self.detail = str(message)
        self.evidence = dict(evidence or {})

    def with_identity(self, provider: str, model_id: str) -> "WorkerGovernedError":
        """Return the same controlled failure attributed to a provider/model."""
        return type(self)(
            self.code,
            self.detail,
            provider=provider,
            model_id=model_id,
            evidence=self.evidence,
        )


class WorkerModelBlocked(WorkerGovernedError):
    """Worker executed (or refused) the request without producing model output."""


class WorkerRequestRejected(WorkerGovernedError):
    """Worker rejected the request or returned an unreadable response."""


class WorkerUnavailable(WorkerGovernedError):
    """Worker could not be reached at all (transport failure)."""


@dataclass(frozen=True)
class WorkerModelResult:
    """Observed outcome of one governed Worker model call.

    The identity fields come from Worker's ``model_execution`` record, which is
    what actually answered; they are not copied from the request.
    """

    text: str
    status: str
    policy: str
    requested_route: str = ""
    requested_model: str = ""
    requested_provider: str = ""
    observed_id: str = ""
    observed_model: str = ""
    observed_provider: str = ""
    matches_request: Any = None
    family: str = "unknown"
    economic_tier: str = ""
    cost_status: str = ""
    cost_amount: Optional[float] = None
    cost_amount_known: bool = False
    input_tokens: Optional[int] = None
    output_tokens: Optional[int] = None
    total_tokens: Optional[int] = None
    usage: dict = field(default_factory=dict)
    cost: dict = field(default_factory=dict)
    latency_ms: Optional[float] = None
    execution_state: str = ""
    fallback_path: tuple = ()
    request_id: str = ""
    work_id: str = ""

    def as_metadata(self) -> dict:
        """Safe execution evidence (never the prompt or generated text)."""
        return {
            "worker_governed": True,
            "status": self.status,
            "policy": self.policy,
            "requested_route": self.requested_route,
            "requested_model": self.requested_model,
            "requested_provider": self.requested_provider,
            "observed_id": self.observed_id,
            "observed_model": self.observed_model,
            "observed_provider": self.observed_provider,
            "matches_request": self.matches_request,
            "model_family": self.family,
            "economic_tier": self.economic_tier,
            "cost_status": self.cost_status,
            "cost": dict(self.cost),
            "usage": dict(self.usage),
            "latency_ms": self.latency_ms,
            "execution_state": self.execution_state,
            "fallback_path": list(self.fallback_path),
            "work_request_id": self.request_id,
            "work_id": self.work_id,
        }

    @classmethod
    def from_work_result(cls, payload: dict, *, policy: str) -> "WorkerModelResult":
        """Parse a ``worker.work-result.v1`` payload or raise a controlled error."""
        if not isinstance(payload, dict):
            raise WorkerRequestRejected(
                "invalid_worker_response", "Worker response was not a JSON object"
            )
        execution = _model_execution(payload)
        work_status = str(payload.get("status") or "")
        model_status = str(execution.get("status") or "")
        evidence = {
            "work_status": work_status or None,
            "model_status": model_status or None,
            "execution_state": execution.get("execution_state"),
            "requested": _as_dict(execution.get("requested")),
            "observed": _as_dict(execution.get("observed")),
            "fallback_path": execution.get("fallback_path"),
        }
        if work_status in _WORK_FAILURE_STATUSES or model_status == "BLOCKED":
            raise WorkerModelBlocked(
                _failure_code(payload, execution),
                _failure_message(payload, execution),
                evidence=evidence,
            )
        if work_status not in _WORK_SUCCESS_STATUSES:
            raise WorkerRequestRejected(
                "invalid_worker_response",
                f"unexpected Work status: {work_status or 'missing'}",
                evidence=evidence,
            )

        requested = _as_dict(execution.get("requested"))
        observed = _as_dict(execution.get("observed"))
        cost = _as_dict(execution.get("cost"))
        usage = _as_dict(execution.get("usage"))
        observed_model = str(observed.get("model") or execution.get("model") or "")
        observed_provider = str(observed.get("provider") or execution.get("provider") or "")
        text = _result_text(payload, execution)
        if not text:
            raise WorkerModelBlocked(
                "empty_output",
                "Worker reported success without model output",
                evidence=evidence,
            )

        amount = cost.get("amount")
        return cls(
            text=text,
            status=model_status or work_status,
            policy=str(requested.get("policy") or policy),
            requested_route=str(requested.get("route") or ""),
            requested_model=str(requested.get("model") or ""),
            requested_provider=str(requested.get("provider") or ""),
            observed_id=str(observed.get("id") or ""),
            observed_model=observed_model,
            observed_provider=observed_provider,
            matches_request=observed.get("matches_request"),
            family=str(observed.get("family") or "unknown"),
            economic_tier=str(cost.get("economic_tier") or ""),
            cost_status=str(cost.get("status") or ""),
            cost_amount=float(amount) if isinstance(amount, (int, float)) else None,
            cost_amount_known=bool(cost.get("amount_known")),
            input_tokens=_optional_int(usage.get("input_tokens")),
            output_tokens=_optional_int(usage.get("output_tokens")),
            total_tokens=_optional_int(usage.get("total_tokens")),
            usage=usage,
            cost=cost,
            latency_ms=(
                float(execution["latency_ms"])
                if isinstance(execution.get("latency_ms"), (int, float))
                else None
            ),
            execution_state=str(execution.get("execution_state") or ""),
            fallback_path=tuple(
                str(item) for item in (execution.get("fallback_path") or []) if isinstance(item, str)
            ),
            request_id=str(payload.get("request_id") or ""),
            work_id=str(payload.get("work_id") or ""),
        )


def _as_dict(value: Any) -> dict:
    return value if isinstance(value, dict) else {}


def _optional_int(value: Any) -> Optional[int]:
    return int(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def _model_execution(payload: dict) -> dict:
    """Worker keeps the runtime record top-level and, for some results, under output."""
    execution = _as_dict(payload.get("model_execution"))
    if execution:
        return execution
    return _as_dict(_as_dict(payload.get("output")).get("model_execution"))


def _failure_code(payload: dict, execution: dict) -> str:
    unresolved = payload.get("unresolved")
    if isinstance(unresolved, list):
        for row in unresolved:
            if isinstance(row, dict) and row.get("code"):
                return str(row["code"])
    error = _as_dict(execution.get("error"))
    if error.get("type"):
        return str(error["type"])
    status = str(payload.get("status") or execution.get("status") or "")
    return status.lower() or "worker_model_failed"


def _failure_message(payload: dict, execution: dict) -> str:
    unresolved = payload.get("unresolved")
    if isinstance(unresolved, list):
        for row in unresolved:
            if isinstance(row, dict) and row.get("message"):
                return str(row["message"])
    error = _as_dict(execution.get("error"))
    if error.get("message"):
        return str(error["message"])
    return str(payload.get("message") or "Worker did not produce model output")


def _result_text(payload: dict, execution: dict) -> str:
    output = payload.get("output")
    if isinstance(output, str) and output.strip():
        return output.strip()
    response = execution.get("response")
    if isinstance(response, str) and response.strip():
        return response.strip()
    return _extract_output_text(payload)


def _probe_succeeded(result: dict) -> bool:
    """True only when Worker reports the route was probed and is admissible."""
    rows = (result or {}).get("results") or []
    if not rows or not isinstance(rows[0], dict):
        return False
    first = rows[0]
    observation = first.get("observation") or {}
    state = first.get("provider_state") or {}
    status = str(observation.get("status") or "").upper()
    admissible = state.get("request_admissible")
    return status in _ADMISSIBLE_STATUSES and admissible not in {"BLOCKED", "DENIED"}


class WorkerModelBridge:
    """Submit governed model work to the loopback Worker.

    The governed path (:meth:`submit_governed`) is the supported interface.
    Legacy discovery/probing and local free/paid route selection remain for
    compatibility with existing callers.
    """

    def __init__(
        self,
        *,
        base_url: str = DEFAULT_WORKER_BASE_URL,
        timeout: float = 10.0,
        discovery_timeout: float = 90.0,
        probe_timeout: float = 200.0,
        cache_ttl_seconds: float = 300.0,
        session: Any = None,
        logger: logging.Logger | None = None,
    ):
        self.base_url = str(base_url).rstrip("/")
        self.timeout = float(timeout)
        # Model discovery shells out to the OpenCode CLI on first use and can
        # take much longer than a normal request.
        self.discovery_timeout = float(discovery_timeout)
        self.probe_timeout = float(probe_timeout)
        self.cache_ttl_seconds = float(cache_ttl_seconds)
        self._session = session
        self._log = logger or log
        self._candidate: Optional[FreeRoute] = None
        self._candidate_at: float = 0.0
        self._blocked_until: float = 0.0
        self._last_error: str = ""

    # ------------------------------------------------------------------
    # transport
    # ------------------------------------------------------------------
    def _http(self):
        if self._session is None:
            import requests  # project dependency; imported lazily so import stays light

            self._session = requests.Session()
        return self._session

    # ------------------------------------------------------------------
    # discovery / probing
    # ------------------------------------------------------------------
    def health(self) -> dict:
        response = self._http().get(f"{self.base_url}/health", timeout=self.timeout)
        response.raise_for_status()
        return response.json()

    def discover_free_models(self, *, refresh: bool = False) -> list[FreeRoute]:
        params: dict[str, str] = {"free": "true"}
        if refresh:
            params["refresh"] = "true"
        response = self._http().get(
            f"{self.base_url}/v1/models/cli", params=params, timeout=self.discovery_timeout
        )
        response.raise_for_status()
        rows = (response.json() or {}).get("models") or []
        routes = [
            FreeRoute.from_cli_row(row)
            for row in rows
            if isinstance(row, dict) and row.get("free") is True and row.get("id")
        ]
        self._log.info("Worker advertised %d free model route(s)", len(routes))
        return routes

    def probe(self, route_id: str, *, max_requests: int = 1) -> dict:
        response = self._http().post(
            f"{self.base_url}/v1/models/probe",
            json={"model": route_id, "max_requests": max(1, min(16, int(max_requests)))},
            timeout=self.probe_timeout,
        )
        response.raise_for_status()
        return response.json()

    def discover_paid_routes(
        self,
        *,
        provider: str = DEFAULT_PAID_PROVIDER,
        max_price_usd_per_million: float = DEFAULT_MAX_PRICE_USD_PER_MILLION,
    ) -> list[FreeRoute]:
        """Cheapest non-free routes for ``provider`` within a hard price cap.

        .. deprecated::
            Local paid-route selection duplicates Worker's spending policy.
            Use :meth:`submit_governed`.

        Uses Worker's own price model (``max_price`` + ``sort=price``) rather than
        a nominated model name, so the cheapest eligible route is chosen from
        whatever the provider currently offers. Worker's probe endpoint only
        accepts zero-priced models, so paid routes cannot be probe-verified —
        selection here is price-based, and failures fall back at call time.
        """
        params = {
            "max_price": str(max_price_usd_per_million),
            "sort": "price",
        }
        response = self._http().get(
            f"{self.base_url}/v1/models/cli", params=params, timeout=self.discovery_timeout
        )
        response.raise_for_status()
        rows = (response.json() or {}).get("models") or []
        routes = [
            FreeRoute.from_cli_row(row)
            for row in rows
            if isinstance(row, dict)
            and row.get("id")
            and row.get("free") is not True
            and str(row.get("provider") or "") == provider
            and float(row.get("price_usd_per_million") or 0.0) <= max_price_usd_per_million
        ]
        routes.sort(key=lambda r: (r.price_usd_per_million, r.id))
        self._log.info(
            "Worker offered %d paid %s route(s) within $%.2f/M",
            len(routes),
            provider,
            max_price_usd_per_million,
        )
        return routes

    def find_route(self, model_id: str) -> Optional[FreeRoute]:
        """Look up a single route (free or paid) in Worker's CLI model list."""
        if not model_id:
            return None
        try:
            response = self._http().get(
                f"{self.base_url}/v1/models/cli", timeout=self.discovery_timeout
            )
            response.raise_for_status()
            for row in (response.json() or {}).get("models") or []:
                if isinstance(row, dict) and str(row.get("id")) == model_id:
                    return FreeRoute.from_cli_row(row)
        except Exception as exc:
            self._last_error = str(exc)
            self._log.warning("Route lookup failed for %s: %s", model_id, exc)
        return None

    def select_route(
        self,
        *,
        allow_free: bool = True,
        allow_paid: bool = False,
        provider: str = DEFAULT_PAID_PROVIDER,
        max_price_usd_per_million: float = DEFAULT_MAX_PRICE_USD_PER_MILLION,
        preferred_model: str = "",
    ) -> Optional[FreeRoute]:
        """Select a route under the free/paid policy flags.

        .. deprecated::
            Stephanie-local route selection. Worker owns free-first routing,
            the preferred model and spending authority; use
            :meth:`submit_governed`.

        An explicit ``preferred_model`` is honoured first (it is the operator's
        named choice, so it is not subject to the price cap), gated only by
        ``allow_paid`` when it is a paid route. Otherwise: probe-verified free
        route, then the cheapest capped paid route when ``allow_paid`` is set.
        Returns ``None`` when nothing qualifies, so callers fall back to Ollama.
        """
        if preferred_model:
            chosen = self.find_route(preferred_model)
            if chosen is None:
                self._log.warning("Preferred model %s not found; using automatic selection", preferred_model)
            elif chosen.is_free and allow_free:
                self._log.info("Selected preferred free route %s", chosen.id)
                return chosen
            elif chosen.is_free:
                self._log.info("Preferred route %s is free but allow_free is false; skipping", chosen.id)
            elif allow_paid:
                self._log.info(
                    "Selected preferred paid route %s ($%.2f/M)",
                    chosen.id,
                    chosen.price_usd_per_million,
                )
                return chosen
            else:
                self._log.info(
                    "Preferred route %s is paid but allow_paid is false; skipping", chosen.id
                )

        if allow_free:
            free = self.select_free_route()
            if free is not None:
                return free
        if not allow_paid:
            return None
        try:
            paid = self.discover_paid_routes(
                provider=provider, max_price_usd_per_million=max_price_usd_per_million
            )
        except Exception as exc:
            self._last_error = str(exc)
            self._log.warning("Paid route discovery failed: %s", exc)
            return None
        if not paid:
            self._log.warning(
                "No %s route at or below $%.2f/M; falling back to the normal provider",
                provider,
                max_price_usd_per_million,
            )
            return None
        chosen = paid[0]
        self._log.info(
            "Selected paid route %s ($%.2f/M)", chosen.id, chosen.price_usd_per_million
        )
        return chosen

    def select_free_route(
        self,
        *,
        candidates: Optional[Iterable[FreeRoute]] = None,
        force: bool = False,
    ) -> Optional[FreeRoute]:
        """Return the first free route that probes as admissible, else ``None``.

        .. deprecated::
            Local route selection. Use :meth:`submit_governed`, which lets
            Worker resolve the route from its policy and verified free pool.

        Falls back silently (returns ``None``) on any Worker/network problem, and
        negative-caches for ``cache_ttl_seconds`` so every call does not re-probe.
        """
        now = time.time()
        if not force:
            if now < self._blocked_until:
                return None
            if self._candidate and (now - self._candidate_at) < self.cache_ttl_seconds:
                return self._candidate

        try:
            routes = list(candidates) if candidates is not None else self.discover_free_models()
        except Exception as exc:  # network down, worker not running, etc.
            self._last_error = str(exc)
            self._log.warning("Worker model discovery unavailable: %s", exc)
            self._blocked_until = now + self.cache_ttl_seconds
            return None

        for route in routes:
            try:
                result = self.probe(route.id)
            except Exception as exc:
                self._last_error = str(exc)
                self._log.warning("Probe failed for free route %s: %s", route.id, exc)
                continue
            if _probe_succeeded(result):
                self._candidate = route
                self._candidate_at = now
                self._log.info("Selected admissible free route %s", route.id)
                return route
            self._last_error = f"not admissible: {route.id}"
            self._log.info("Free route %s is not admissible; skipping", route.id)

        self._blocked_until = now + self.cache_ttl_seconds
        self._log.warning(
            "No admissible free route (%d tried); falling back to the normal provider",
            len(routes),
        )
        return None

    # ------------------------------------------------------------------
    # governed invocation (Worker owns routing, WORKER-ROUTING-03)
    # ------------------------------------------------------------------
    def submit_governed(
        self,
        prompt: str,
        *,
        app: str = "stephanie",
        policy: str = DEFAULT_GOVERNED_POLICY,
        data_policy: str = DEFAULT_DATA_POLICY,
        timeout_ms: Optional[int] = None,
        max_output_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
    ) -> WorkerModelResult:
        """Submit one model call to Worker without naming a physical model.

        The request carries only the application identity, a named Worker
        policy and the caller's data policy::

            execution:  {"backend": "model", "policy": "<policy>"}
            parameters: {"data_policy": "<data_policy>", ...}

        Worker resolves the route from its own policy/free pool and records the
        observed identity. ``data_policy`` defaults to ``private`` so content
        cannot reach a training-enabled free route unless the caller explicitly
        classifies it as ``training_allowed``.

        Returns :class:`WorkerModelResult` with the observed model identity,
        provider, policy, cost and usage. Raises :class:`WorkerModelBlocked`
        (Worker's failure code), :class:`WorkerRequestRejected` (HTTP/protocol
        error) or :class:`WorkerUnavailable` (transport failure).
        """
        if data_policy not in GOVERNED_DATA_POLICIES:
            raise ValueError(
                f"unsupported Worker data policy {data_policy!r}; "
                f"expected one of {sorted(GOVERNED_DATA_POLICIES)}"
            )
        parameters: dict = {"data_policy": data_policy}
        if timeout_ms is not None:
            parameters["timeout_ms"] = max(1, min(180_000, int(timeout_ms)))
        if max_output_tokens is not None:
            parameters["max_output_tokens"] = max(1, int(max_output_tokens))
        if temperature is not None:
            parameters["temperature"] = float(temperature)
        body = {
            "schema": WORK_REQUEST_SCHEMA,
            "app": app,
            "objective": prompt,
            # No "model": Worker owns route selection. Naming a route here
            # would bypass its policy, pool and spending authority.
            "execution": {"backend": "model", "policy": str(policy)},
            "parameters": parameters,
            "options": {"acceptance": "automatic"},
        }
        try:
            response = self._http().post(
                f"{self.base_url}/v1/work", json=body, timeout=self.probe_timeout
            )
        except Exception as exc:
            raise WorkerUnavailable(
                "worker_unavailable",
                f"Worker is not reachable: {type(exc).__name__}: {exc}",
                evidence={"base_url": self.base_url},
            ) from exc

        status_code = int(getattr(response, "status_code", 200) or 200)
        try:
            payload = response.json()
        except Exception:
            payload = None
        if status_code >= 400:
            error = _as_dict(_as_dict(payload).get("error"))
            raise WorkerRequestRejected(
                str(error.get("code") or f"http_{status_code}"),
                str(error.get("message") or f"Worker returned HTTP {status_code}"),
                evidence={"http_status": status_code},
            )
        return WorkerModelResult.from_work_result(payload, policy=str(policy))

    # ------------------------------------------------------------------
    # legacy invocation (local route selection: deprecated)
    # ------------------------------------------------------------------
    def submit_prompt(self, prompt: str, *, route: FreeRoute, app: str = "stephanie") -> str:
        """Run a prompt through Worker for ``route`` and return the result text.

        .. deprecated::
            Selects and names a physical model locally. Use
            :meth:`submit_governed`, which lets Worker own routing.

        Worker invokes models inside a Work task, so this posts a Work request
        whose objective is the prompt and whose execution selects the route.
        Raises :class:`FreeRouteUnavailable` if Worker reports no usable output.
        """
        body = {
            "schema": "worker.work-request.v1",
            "app": app,
            "objective": prompt,
            "execution": {"model": route.id},
            "options": {"acceptance": "automatic"},
        }
        response = self._http().post(f"{self.base_url}/v1/work", json=body, timeout=self.probe_timeout)
        response.raise_for_status()
        payload = response.json() or {}
        text = _extract_output_text(payload)
        if not text:
            raise FreeRouteUnavailable(
                f"Worker returned no output text for route {route.id}"
            )
        return text

    # ------------------------------------------------------------------
    def status(self) -> dict:
        return {
            "base_url": self.base_url,
            "candidate": self._candidate.id if self._candidate else None,
            "blocked_until": self._blocked_until or None,
            "last_error": self._last_error or None,
        }


def _extract_output_text(payload: dict) -> str:
    """Best-effort extraction of generated text from a worker.work-result payload."""
    if not isinstance(payload, dict):
        return ""
    for key in ("output_text", "output", "text", "stdout", "answer"):
        value = payload.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    result = payload.get("result")
    if isinstance(result, dict):
        for key in ("output_text", "output", "text", "summary"):
            value = result.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
    for attempt in (payload.get("attempts") or []):
        if isinstance(attempt, dict):
            value = attempt.get("output_text") or attempt.get("output")
            if isinstance(value, str) and value.strip():
                return value.strip()
    return ""


class WorkerModelProvider(ModelProvider):
    """Model-runtime provider that submits governed model calls to the local Worker.

    The provider names no physical model and performs no local route selection:
    :meth:`invoke` sends Worker's policy name and the caller's data policy, then
    records the identity Worker observed. A Worker BLOCKED/failure is raised as
    a :class:`WorkerGovernedError` carrying Worker's failure code; it is never
    converted into a different model's answer.
    """

    def __init__(
        self,
        bridge: WorkerModelBridge,
        *,
        provider_name: str = "worker",
        policy: str = DEFAULT_GOVERNED_POLICY,
        data_policy: str = DEFAULT_DATA_POLICY,
    ):
        self.bridge = bridge
        self._provider_name = provider_name
        self._policy = policy
        self._data_policy = data_policy

    def supports(self, model: Model) -> bool:
        return model.provider == self._provider_name

    async def health(self) -> ProviderHealth:
        try:
            info = self.bridge.health()
            return ProviderHealth(healthy=True, provider=self._provider_name, detail=str(info.get("status", "")))
        except Exception as exc:  # pragma: no cover - defensive
            return ProviderHealth(healthy=False, provider=self._provider_name, detail=str(exc))

    async def invoke(self, request: ModelRequest) -> ModelResponse:
        model = request.model if isinstance(request.model, Model) else Model.from_ref(str(request.model))
        prompt = request.prompt or next(
            (m.content for m in reversed(request.messages or []) if m.role == "user"), ""
        )
        if not str(prompt).strip():
            raise ProviderInvocationError(self._provider_name, model.id, "empty prompt")
        request_metadata = dict(request.metadata or {})
        policy = str(request_metadata.get("worker_policy") or self._policy)
        data_policy = str(request_metadata.get("data_policy") or self._data_policy)
        timeout_ms = request_metadata.get("timeout_ms")
        started = time.perf_counter()
        try:
            result = await asyncio.to_thread(
                self.bridge.submit_governed,
                prompt,
                policy=policy,
                data_policy=data_policy,
                timeout_ms=int(timeout_ms) if isinstance(timeout_ms, (int, float)) else None,
                max_output_tokens=request.max_tokens,
                temperature=request.temperature,
            )
        except WorkerGovernedError as exc:
            raise exc.with_identity(self._provider_name, model.id) from exc
        latency_ms = (time.perf_counter() - started) * 1000.0
        usage = ModelUsage(
            input_tokens=result.input_tokens,
            output_tokens=result.output_tokens,
            total_tokens=result.total_tokens,
            latency_ms=result.latency_ms if result.latency_ms is not None else latency_ms,
        )
        if result.cost_amount_known and result.cost_amount is not None:
            usage.estimated_cost_usd = Decimal(str(result.cost_amount))
        metadata = result.as_metadata()
        metadata["worker_provider"] = self._provider_name
        return ModelResponse(
            request_id=request.trace_id or result.request_id,
            model_id=result.observed_id or result.observed_model or model.id,
            provider=result.observed_provider or self._provider_name,
            output_text=result.text,
            usage=usage,
            latency_ms=latency_ms,
            finish_reason="stop",
            created_at=datetime.now(timezone.utc),
            metadata=metadata,
        )


def prefer_free_route(
    *,
    base_url: str = DEFAULT_WORKER_BASE_URL,
    bridge: Optional[WorkerModelBridge] = None,
    logger: logging.Logger | None = None,
) -> Optional[FreeRoute]:
    """Convenience: return an admissible free route, or ``None`` to fall back.

    .. deprecated::
        Local route selection. Use :meth:`WorkerModelBridge.submit_governed`.

    Never raises for the "no free route" case — callers treat ``None`` as
    "use the normal provider".
    """
    bridge = bridge or WorkerModelBridge(base_url=base_url, logger=logger)
    try:
        return bridge.select_free_route()
    except Exception as exc:  # pragma: no cover - defensive
        (logger or log).warning("Free-route selection failed: %s", exc)
        return None
