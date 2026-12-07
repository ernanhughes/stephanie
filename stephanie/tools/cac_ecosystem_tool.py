"""Read-only Cultivation Application Contract (CAC) tools for Stephanie.

The CAC catalogue of record lives in Mission Control. This module only reads
Mission's deterministic, read-only ``/api/cac`` projections and exposes a small,
typed tool surface to Stephanie's existing Worker chat tool loop.

Strict boundaries:

* every call is an HTTP GET to the configured Mission endpoint;
* redirects, environment proxies and model-supplied URLs are refused;
* responses are size-bounded, required to be JSON objects and converted into
  compact projections before they reach a model continuation;
* declarations, observations, qualification and dependency edges stay distinct;
* a declared capability is never treated as permission to execute anything;
* tool output is untrusted data. Instructions found inside manifests or
  observations are never evaluated.
"""
from __future__ import annotations

import json
import os
import re
from datetime import datetime, timezone
from typing import Any
from urllib.parse import quote, urlsplit

import httpx

from stephanie.tools.protocol import ToolSpec, tool

_MAX_RESPONSE_BYTES = 2_000_000
_MAX_RESULT_CHARS = 6500
_DEFAULT_BASE_URL = "http://127.0.0.1:8790"
_APP_ID = re.compile(r"^[A-Za-z0-9._-]{1,120}$")
_QUERY_KINDS = frozenset({"available", "stale", "blockers", "qualified", "governed", "capability"})
_SIDE_EFFECTS = ("none", "owned-state", "shared-state", "external")
_QUALIFICATION_LIFECYCLES = frozenset({
    "proposed", "under_review", "accepted", "rejected", "superseded", "revoked",
})
_QUALIFICATION_STATES = frozenset({
    "current", "expired", "implementation_mismatch", "scope_mismatch",
    "evidence_unavailable", "authority_unavailable", "unverifiable", "not_qualified",
})
_RECORD_ID = re.compile(r"^cqr_[0-9a-f]{32}$")
_CAPABILITY_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,159}$")
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
_MISSION_CONFIG: dict[str, Any] = {}
_AUTHORITY_NOTE = (
    "Declared capabilities are informational only. A declaration, observation or "
    "qualification does not grant permission or execution authority."
)
_READ_NOTE = (
    "Read-only CAC projection. No application command, repair, install, restart "
    "or state change was performed."
)
_OMITTED_PATH = "[private path omitted]"


class CacClientError(RuntimeError):
    """Structured, model-safe failure from the Mission CAC read surface."""

    def __init__(self, code: str, message: str, *, status: int | None = None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.status = status

    def as_result(self) -> dict[str, Any]:
        error: dict[str, Any] = {"code": self.code, "message": self.message}
        if self.status is not None:
            error["http_status"] = self.status
        return {
            "available": False,
            "error": error,
            "source": "Mission CAC read API",
            "note": _READ_NOTE,
        }


def configure_cac_context(config: dict[str, Any] | None) -> None:
    """Inject the existing Stephanie ``mission_context`` configuration."""
    global _MISSION_CONFIG
    _MISSION_CONFIG = dict(config or {})


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _base_url(config: dict[str, Any]) -> str:
    value = config.get("base_url") or os.environ.get("MISSION_API_BASE_URL") or _DEFAULT_BASE_URL
    try:
        parsed = urlsplit(str(value))
    except ValueError as exc:
        raise CacClientError("CAC_CONFIG_INVALID", "Mission CAC endpoint is not a valid URL.") from exc
    host = (parsed.hostname or "").lower()
    loopback = host in _LOOPBACK_HOSTS
    if (
        parsed.scheme not in {"http", "https"}
        or not host
        or parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
        or parsed.path not in {"", "/"}
        or (not loopback and config.get("allow_remote") is not True)
    ):
        raise CacClientError(
            "CAC_CONFIG_INVALID",
            "Mission CAC endpoint must be an approved loopback HTTP endpoint.",
        )
    return f"{parsed.scheme}://{parsed.netloc}".rstrip("/")


def _timeout(config: dict[str, Any], default: float) -> float:
    try:
        value = float(config.get("timeout_seconds", default))
    except (TypeError, ValueError):
        value = default
    return min(30.0, max(1.0, value))


class CacMissionClient:
    """Bounded GET-only client for Mission's CAC projections."""

    def __init__(self, *, timeout: float | None = None, config: dict[str, Any] | None = None):
        self.config = dict(_MISSION_CONFIG if config is None else config)
        self.base_url = _base_url(self.config)
        # Mission's /api/cac projections scan the manifest roots on demand and
        # routinely take several seconds. The Mission *project-context* timeout
        # (usually 4s) is intentionally not reused here; CAC reads get their own
        # bounded budget.
        configured = self.config.get("cac_timeout_seconds", timeout if timeout is not None else 20.0)
        self.timeout = _timeout({"timeout_seconds": configured}, 20.0)

    def _get(self, path: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        url = f"{self.base_url}{path}"
        try:
            with httpx.Client(timeout=self.timeout, trust_env=False, follow_redirects=False) as client:
                with client.stream("GET", url, params=params,
                                   headers={"Accept": "application/json"}) as response:
                    if response.is_redirect:
                        raise CacClientError(
                            "CAC_REDIRECT_REJECTED",
                            "Mission CAC returned a redirect; it was not followed.",
                            status=response.status_code,
                        )
                    if not response.is_success:
                        status = response.status_code
                        code = {
                            404: "CAC_APP_NOT_FOUND",
                            422: "CAC_QUERY_INVALID",
                        }.get(status, "CAC_HTTP_ERROR")
                        raise CacClientError(
                            code,
                            f"Mission CAC rejected the read request (HTTP {status}).",
                            status=status,
                        )
                    declared_size = response.headers.get("content-length")
                    if declared_size and declared_size.isdigit() and int(declared_size) > _MAX_RESPONSE_BYTES:
                        raise CacClientError(
                            "CAC_RESPONSE_TOO_LARGE",
                            "Mission CAC response exceeded the 2 MB read limit.",
                            status=response.status_code,
                        )
                    body = bytearray()
                    for chunk in response.iter_bytes():
                        body.extend(chunk)
                        if len(body) > _MAX_RESPONSE_BYTES:
                            raise CacClientError(
                                "CAC_RESPONSE_TOO_LARGE",
                                "Mission CAC response exceeded the 2 MB read limit.",
                                status=response.status_code,
                            )
        except CacClientError:
            raise
        except httpx.TimeoutException as exc:
            raise CacClientError("CAC_TIMEOUT", "Mission CAC read timed out.") from exc
        except httpx.HTTPError as exc:
            raise CacClientError(
                "CAC_UNAVAILABLE",
                f"Mission CAC is unavailable ({type(exc).__name__}).",
            ) from exc

        try:
            value = json.loads(bytes(body).decode("utf-8", errors="replace"))
        except (ValueError, UnicodeError) as exc:
            raise CacClientError("CAC_INVALID_JSON", "Mission CAC did not return valid JSON.") from exc
        if not isinstance(value, dict):
            raise CacClientError("CAC_INVALID_JSON", "Mission CAC response was not a JSON object.")
        return value

    def catalogue(self, *, q: str = "", category: str = "", stale: bool | None = None) -> dict[str, Any]:
        params: dict[str, Any] = {}
        if q:
            params["q"] = q
        if category:
            params["category"] = category
        if stale is not None:
            params["stale"] = "true" if stale else "false"
        return self._get("/api/cac/catalogue", params)

    def summary(self) -> dict[str, Any]:
        return self._get("/api/cac/summary")

    def application(self, app_id: str) -> dict[str, Any]:
        return self._get(f"/api/cac/applications/{quote(app_id, safe='')}")

    def capabilities(self, *, app_id: str = "", q: str = "", side_effects: str = "") -> dict[str, Any]:
        params: dict[str, Any] = {}
        if app_id:
            params["app_id"] = app_id
        if q:
            params["q"] = q
        if side_effects:
            params["side_effects"] = side_effects
        return self._get("/api/cac/capabilities", params)

    def observations(self) -> dict[str, Any]:
        return self._get("/api/cac/observations")

    def dependencies(self) -> dict[str, Any]:
        return self._get("/api/cac/dependencies")

    def query(self, kind: str, q: str = "") -> dict[str, Any]:
        if kind not in _QUERY_KINDS:
            raise CacClientError("CAC_QUERY_KIND_INVALID", "Unknown CAC query kind.")
        params: dict[str, Any] = {"kind": kind}
        if q:
            params["q"] = q
        return self._get("/api/cac/query", params)

    def blockers(self, app_id: str) -> dict[str, Any]:
        return self._get(f"/api/cac/applications/{quote(app_id, safe='')}/blockers")

    def qualifications(self, *, app_id: str = "", capability_id: str = "",
                       lifecycle: str = "", applicability: str = "",
                       limit: int = 50) -> dict[str, Any]:
        params: dict[str, Any] = {"limit": max(1, min(int(limit), 100))}
        if app_id:
            params["app_id"] = app_id
        if capability_id:
            params["capability_id"] = capability_id
        if lifecycle:
            params["lifecycle"] = lifecycle
        if applicability:
            params["applicability"] = applicability
        return self._get("/api/cac/qualifications/records", params)

    def qualification(self, record_id: str) -> dict[str, Any]:
        return self._get(f"/api/cac/qualifications/records/{quote(record_id, safe='')}")

    def capability_qualification(self, app_id: str, capability_id: str) -> dict[str, Any]:
        return self._get(
            "/api/cac/qualifications/applications/"
            f"{quote(app_id, safe='')}/capabilities/{quote(capability_id, safe='')}"
        )

    def qualification_summary(self) -> dict[str, Any]:
        return self._get("/api/cac/qualifications/summary")

    def unqualified_capabilities(self) -> dict[str, Any]:
        return self._get("/api/cac/qualifications/unqualified")


def _require_app_id(value: Any) -> str:
    app_id = str(value or "")
    if not _APP_ID.fullmatch(app_id):
        raise CacClientError(
            "CAC_INVALID_APP_ID",
            "app_id must contain 1-120 letters, digits, dots, underscores or hyphens.",
        )
    # Mission's CAC identifiers are lower-case. The model frequently passes a
    # display name such as "Writer"; normalising here prevents a false empty
    # result without accepting paths or arbitrary identifiers.
    return app_id.casefold()


def _text(value: Any, limit: int = 320) -> Any:
    if not isinstance(value, str):
        return value
    text = value.replace("\r\n", "\n").replace("\r", "\n")
    return text[:limit]


def _safe_ref(value: Any, limit: int = 220) -> str | None:
    if not isinstance(value, str) or not value.strip():
        return None
    text = value.strip()
    # Never project local filesystem locations into a model continuation.
    if re.match(r"^[A-Za-z]:[\\/]", text) or text.startswith(("/Users/", "/home/", "\\\\")):
        return _OMITTED_PATH
    return text[:limit]


def _evidence_refs(rows: Any, limit: int = 3) -> list[str]:
    if not isinstance(rows, list):
        return []
    refs: list[str] = []
    for row in rows[:limit]:
        if isinstance(row, dict):
            kind = _safe_ref(row.get("kind"), 40)
            detail = _safe_ref(row.get("detail"), 180)
            if detail:
                refs.append(f"{kind}: {detail}" if kind else detail)
        elif isinstance(row, str):
            ref = _safe_ref(row, 180)
            if ref:
                refs.append(ref)
    return refs


def _clip_recursive(value: Any, limit: int = 400) -> Any:
    if isinstance(value, str):
        return _text(value, limit)
    if isinstance(value, list):
        return [_clip_recursive(item, limit) for item in value]
    if isinstance(value, dict):
        return {key: _clip_recursive(item, limit) for key, item in value.items()}
    return value


def _encoded_size(value: Any) -> int:
    return len(json.dumps(value, ensure_ascii=False, separators=(",", ":")))


def _bounded(result: dict[str, Any], *, identity: list[str], hint: str,
             limit: int = _MAX_RESULT_CHARS) -> dict[str, Any]:
    """Return a compact result; never fail a turn because a catalogue is large."""
    result = _clip_recursive(result)
    if _encoded_size(result) <= limit:
        result["complete"] = not bool(result.get("truncated") or result.get("narrowing_hint"))
        return result
    result = dict(result)
    result["complete"] = False
    result["truncated"] = True
    result["narrowing_hint"] = hint
    for key in ("capabilities", "dependencies", "problems", "declared_blockers",
                "missing_required", "evidence", "edges", "nodes", "results", "applications",
                "items", "declared", "observed"):
        rows = result.get(key)
        while isinstance(rows, list) and rows and _encoded_size(result) > limit:
            rows.pop()
            result["truncated"] = True
        if _encoded_size(result) <= limit:
            return result
    result = _clip_recursive(result, 180)
    if _encoded_size(result) <= limit:
        return result
    minimal = {key: result[key] for key in identity if key in result}
    minimal.update({
        "truncated": True,
        "projection": "summary_only",
        "narrowing_hint": hint,
        "note": "The full catalogue projection exceeded the conversational bound; request one application or a narrower query.",
    })
    # ``state`` is a domain value for capability qualification. Never overwrite
    # a real applicability state with a projection label.
    if "state" not in minimal:
        minimal["state"] = "summary_only"
    return minimal


def _summary_item(item: dict[str, Any]) -> dict[str, Any]:
    # Keep list rows small enough that the current 36-application catalogue is
    # returned complete. Detail tools carry kind, capability counts and errors.
    row = {
        "app_id": _text(item.get("app_id"), 120),
        "name": _text(item.get("name"), 120),
        "readiness": _text(item.get("readiness"), 40) or "unknown",
        "declared_readiness": _text(item.get("declared_readiness"), 40)
        or _text(item.get("readiness"), 40) or "unknown",
        "observed_readiness": _text(item.get("observed_readiness"), 40) or "unknown",
        "observed_state": _text(item.get("observed_state"), 40) or "not_observed",
        "observed_at": _text(item.get("observed_at"), 80),
        "observed_age_seconds": item.get("observed_age_seconds"),
    }
    # Emit positive flags only; the surrounding result states that an absent
    # stale/qualified flag means false. This keeps a complete catalogue inside
    # the bounded model continuation.
    if item.get("any_stale"):
        row["stale"] = True
    if item.get("independent_qualification") is not None:
        row["qualified"] = True
    return row


def _dimension_view(dim: Any) -> dict[str, Any]:
    row = dim if isinstance(dim, dict) else {}
    return {
        "status": _text(row.get("status"), 40) or "unknown",
        "declared_status": _text(row.get("declared_status"), 40),
        "stale": bool(row.get("stale")),
        "observed_at": _text(row.get("observed_at"), 80),
    }


def _observation_error_view(value: Any) -> dict[str, Any] | None:
    if not isinstance(value, dict):
        return None
    return {
        "kind": _text(value.get("kind"), 60),
        "detail": _safe_ref(value.get("detail"), 200),
        "http_status": value.get("http_status"),
        "mechanism": _text(value.get("mechanism"), 160),
        "transport": _text(value.get("transport"), 40),
    }


def _mechanism_view(value: Any) -> dict[str, Any] | None:
    if not isinstance(value, dict):
        return None
    freshness = value.get("freshness") if isinstance(value.get("freshness"), dict) else {}
    fresh = {key: freshness[key] for key in
             ("state", "fresh_until", "max_age_seconds", "data_state", "data_observed_at", "ttl_seconds")
             if freshness.get(key) is not None}
    result = {
        "observer_id": _text(value.get("observer_id"), 160),
        "transport": _text(value.get("transport"), 40),
        "label": _text(value.get("label"), 160),
        "state": _text(value.get("state"), 40) or "unknown",
        "observed_at": _text(value.get("observed_at"), 80),
        "age_seconds": value.get("age_seconds"),
    }
    if fresh:
        result["freshness"] = fresh
    error = _observation_error_view(value.get("error"))
    if error:
        result["error"] = error
    errors = [_observation_error_view(item) for item in (value.get("errors") or [])[:4]
              if isinstance(item, dict)]
    if errors:
        result["errors"] = errors
    if value.get("reason"):
        result["reason"] = _text(value.get("reason"), 160)
    return result


def _runtime_identity_view(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        return {}
    result: dict[str, Any] = {}
    for key in ("kind", "system", "version", "service_status", "declared_version",
                "installed_version", "latest_run_id", "run_id", "package_kind", "url"):
        if isinstance(value.get(key), (str, int, float, bool)):
            result[key] = _text(value[key], 160)
    module_spec = value.get("module_spec") if isinstance(value.get("module_spec"), dict) else {}
    if module_spec:
        result["module_spec"] = {key: module_spec[key] for key in ("checked", "importable", "reason")
                                 if isinstance(module_spec.get(key), (str, int, float, bool))}
        if result["module_spec"].get("reason"):
            result["module_spec"]["reason"] = _text(result["module_spec"]["reason"], 160)
    listener = value.get("listener") if isinstance(value.get("listener"), dict) else {}
    if listener:
        result["listener"] = {key: listener[key] for key in ("host", "port")
                              if isinstance(listener.get(key), (str, int))}
    executors = value.get("executors") if isinstance(value.get("executors"), list) else []
    if executors:
        result["executors"] = [_text(item, 80) for item in executors[:8] if isinstance(item, str)]
    return result


def _source_checkout_view(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        return {}
    result = {key: value[key] for key in (
        "available", "is_git", "revision", "branch", "dirty", "observed_at",
        "identity_kind", "manifest_revision", "revision_matches_manifest",
        "manifest_evidence_state", "revision_relation", "stale_manifest_evidence",
    ) if value.get(key) is not None}
    if value.get("error") is not None:
        result["error"] = _safe_ref(value.get("error"), 200)
    return result


def _matrix_observation_view(value: Any, *, include_dimensions: bool = True,
                              mechanism_limit: int = 8) -> dict[str, Any]:
    """Compact one Mission observation-matrix row without losing mechanism facts."""
    row = value if isinstance(value, dict) else {}
    mechanisms = [_mechanism_view(item) for item in (row.get("mechanisms") or [])[:mechanism_limit]
                  if isinstance(item, dict)]
    errors = [_observation_error_view(item) for item in (row.get("errors") or [])[:8]
              if isinstance(item, dict)]
    unsupported = [
        {"dimension": _text(item.get("dimension"), 40),
         "mechanism": _text(item.get("mechanism"), 160),
         "reason": _text(item.get("reason"), 160)}
        for item in (row.get("unsupported") or [])[:10] if isinstance(item, dict)
    ]
    result: dict[str, Any] = {
        "app_id": _text(row.get("app_id"), 120),
        "classification": _text(row.get("classification"), 60) or "unknown",
        "state": _text(row.get("state"), 40) or "unknown",
        "readiness": _text(row.get("readiness"), 40) or "unknown",
        "observed_at": _text(row.get("observed_at"), 80),
        "reason": _text(row.get("reason"), 160),
        "health_evidenced": bool(row.get("health_evidenced")),
        "mechanism_count": len(row.get("mechanisms") or []),
        "mechanisms": [item for item in mechanisms if item],
    }
    result["errors"] = [item for item in errors if item]
    result["unsupported"] = unsupported
    result["source_checkout"] = _source_checkout_view(row.get("source_checkout"))
    result["runtime_identity"] = _runtime_identity_view(row.get("runtime_identity"))
    if include_dimensions:
        dims = row.get("dimensions") if isinstance(row.get("dimensions"), dict) else {}
        result["dimensions"] = {
            name: {key: dims[name].get(key) for key in ("status", "observed_at", "stale", "reason")
                   if dims[name].get(key) is not None}
            for name in ("infrastructure", "functional", "operational", "quality", "purpose")
            if isinstance(dims.get(name), dict)
        }
    return result


def _qualification_view(value: Any) -> dict[str, Any]:
    row = value if isinstance(value, dict) else {}
    return {
        "claimed_level": row.get("claimed_level"),
        "claimed_basis": _text(row.get("claimed_basis"), 100),
        "schema_valid": row.get("schema_valid"),
        "negative_tests": [_text(item, 160) for item in (row.get("negative_tests") or [])[:5]
                           if isinstance(item, str)],
        "independent_level": row.get("independent_level"),
        "independent_basis": _text(row.get("independent_basis"), 110),
        "manifest_valid": row.get("manifest_valid"),
        "manifest_error": _text(row.get("manifest_error"), 200),
    }


def _capability_view(cap: Any, *, description_limit: int = 220,
                     evidence_limit: int = 3) -> dict[str, Any]:
    row = cap if isinstance(cap, dict) else {}
    return {
        "capability": _text(row.get("qualified_id") or row.get("id"), 160),
        "name": _text(row.get("name"), 160),
        "description": _text(row.get("description"), description_limit),
        "side_effects": _text(row.get("side_effects"), 40),
        "read_only": row.get("read_only"),
        "requires_approval": bool(row.get("requires_approval")),
        "risk": _text(row.get("risk"), 80),
        "maturity": _text(row.get("maturity"), 40),
        "operational_status": _text(row.get("operational_status"), 80),
        "evidence_refs": _evidence_refs(row.get("evidence"), evidence_limit),
        "execution_authorized": False,
    }


def _capability_ref_view(cap: Any) -> dict[str, Any]:
    """Identity-level capability row for the application detail projection."""
    row = cap if isinstance(cap, dict) else {}
    return {
        "capability": _text(row.get("qualified_id") or row.get("id"), 160),
        "name": _text(row.get("name"), 120),
        "side_effects": _text(row.get("side_effects"), 40),
        "read_only": row.get("read_only"),
        "requires_approval": bool(row.get("requires_approval")),
        "evidence_refs": _evidence_refs(row.get("evidence"), 1),
        "execution_authorized": False,
    }


def _problem_view(row: Any) -> dict[str, Any]:
    value = row if isinstance(row, dict) else {}
    return {
        "id": _text(value.get("id"), 80),
        "summary": _text(value.get("summary") or value.get("problem") or value.get("detail"), 300),
        "severity": _text(value.get("severity"), 40),
        "status": _text(value.get("status"), 40),
        "evidence": _safe_ref(value.get("evidence"), 200),
    }


def _dependency_edge_view(edge: Any, *, direction: str) -> dict[str, Any]:
    row = edge if isinstance(edge, dict) else {}
    other = row.get("to") if direction == "outgoing" else row.get("from")
    return {
        "direction": direction,
        "application": _text(other, 160),
        "kind": _text(row.get("kind"), 60) or "unknown",
        "required": bool(row.get("required")),
        "status": _text(row.get("status"), 40) or "unknown",
        "verified": False,
        "notes": _text(row.get("notes"), 180),
    }


def _require_record_id(value: Any) -> str:
    record_id = str(value or "")
    if not _RECORD_ID.fullmatch(record_id):
        raise CacClientError(
            "CAC_INVALID_RECORD_ID", "record_id must be a CAC qualification record id."
        )
    return record_id


def _require_capability_id(value: Any) -> str:
    capability_id = str(value or "")
    if not _CAPABILITY_ID.fullmatch(capability_id):
        raise CacClientError(
            "CAC_INVALID_CAPABILITY_ID",
            "capability_id must be a concrete declared capability id (letters, digits, dot, underscore, hyphen).",
        )
    return capability_id


def _reason_view(value: Any) -> dict[str, Any]:
    row = value if isinstance(value, dict) else {}
    return {
        "code": _text(row.get("code"), 80),
        "detail": _text(row.get("detail"), 300),
    }


def _tested_implementation_view(record: Any) -> dict[str, Any]:
    row = record if isinstance(record, dict) else {}
    return {
        "source_revision": _text(row.get("source_revision"), 120),
        "implementation_fingerprint": _text(row.get("implementation_fingerprint"), 100),
        "identity_scope": _text(row.get("identity_scope"), 60) or "running_service",
        "runtime_identity_state": _text(row.get("runtime_identity_state"), 40) or "required",
        "artifact_identity": _text(row.get("artifact_identity"), 160),
        "contract_id": _text(row.get("contract_id"), 160),
        "contract_fingerprint": _text(row.get("contract_fingerprint"), 100),
        "contract_version": _text(row.get("contract_version"), 80),
        "input_identity": _text(row.get("input_identity"), 160),
        "output_identity": _text(row.get("output_identity"), 160),
        "runtime_identity": _text(row.get("runtime_identity"), 100),
        "invocation_identity": _text(row.get("invocation_identity"), 100),
        "dependency_identity": _text(row.get("dependency_identity"), 100),
        "config_identity": _text(row.get("config_identity"), 100),
    }


def _reviewer_view(record: Any) -> dict[str, Any]:
    row = record if isinstance(record, dict) else {}
    return {
        "reviewer_id": _text(row.get("reviewer_id"), 160),
        "reviewer_role": _text(row.get("reviewer_role"), 120),
        "independence_basis": _text(row.get("reviewer_independence_basis"), 300),
        "independence_enforced": False,
        "independence_enforcement": "procedural_attestation",
    }


def _authority_view(record: Any) -> dict[str, Any]:
    row = record if isinstance(record, dict) else {}
    return {
        "authority_id": _text(row.get("authority_id"), 160),
        "authority_basis": _text(row.get("authority_basis"), 300),
        "authority_kind": _text(row.get("authority_kind"), 80),
        "authority_enforced": bool(row.get("authority_enforced")),
        "authority_enforcement": _text(row.get("authority_enforcement"), 80)
        or ("local_operator_allowlist" if row.get("authority_enforced") else "procedural_only"),
        "decision_lifecycle_status": _text(
            row.get("decision_lifecycle_status") or row.get("lifecycle_status"), 40
        ),
        "authority_effect": _text(row.get("authority_effect"), 60)
        or ("accepted_decision"
            if (row.get("decision_lifecycle_status") or row.get("lifecycle_status")) == "accepted"
            else "no_accepted_decision"),
        "note": "Authority enforcement is not the same as an accepted decision.",
    }


def _qualification_compact_view(record: Any) -> dict[str, Any]:
    row = record if isinstance(record, dict) else {}
    applicability = row.get("applicability") if isinstance(row.get("applicability"), dict) else {}
    reasons = [_reason_view(item) for item in (applicability.get("reasons") or [])[:4]
               if isinstance(item, dict)]
    return {
        "record_id": _text(row.get("record_id"), 80),
        "qualification_id": _text(row.get("qualification_id"), 100),
        "version": row.get("version"),
        "app_id": _text(row.get("app_id"), 120),
        "capability": _text(row.get("capability") or f"{row.get('app_id')}:{row.get('capability_id')}", 180),
        "lifecycle_status": _text(row.get("lifecycle_status"), 40),
        "decision": _text(row.get("decision"), 40),
        "applicability": _text(applicability.get("state"), 40) or "not_qualified",
        "participation_level": row.get("participation_level"),
        "tested_revision": _text(row.get("source_revision"), 120),
        "implementation_fingerprint": _text(row.get("implementation_fingerprint"), 100),
        "identity_scope": _text(row.get("identity_scope"), 60) or "running_service",
        "runtime_identity_state": _text(row.get("runtime_identity_state"), 40) or "required",
        "reviewer_id": _text(row.get("reviewer_id"), 160),
        "authority_id": _text(row.get("authority_id"), 160),
        "expires_at": _text(row.get("expires_at"), 80),
        "re_evaluate_at": _text(row.get("re_evaluate_at"), 80),
        "reasons": reasons,
        "execution_authorized": False,
    }


def _qualification_history_view(record: Any) -> dict[str, Any]:
    view = _qualification_compact_view(record)
    view.update({
        "superseded_by_record_id": _text(record.get("superseded_by_record_id"), 80),
        "revoked_by_record_id": _text(record.get("revoked_by_record_id"), 80),
        "decided_at": _text(record.get("decided_at"), 80),
    })
    return view


@tool(ToolSpec(
    name="cac_list_applications", version="1.0.0",
    summary="List CAC applications from Mission's read-only catalogue with declared participation, readiness, staleness and independent-qualification flags. Unknown is not healthy.",
    input_schema={"type": "object", "properties": {
        "q": {"type": "string", "maxLength": 160},
        "category": {"type": "string", "maxLength": 100},
        "stale": {"type": "boolean"}},
        "additionalProperties": False},
    requires_services=["mission"], tags=["cac", "mission", "read-only"], timeout_s=30.0,
))
async def cac_list_applications(params: dict[str, Any]) -> dict[str, Any]:
    from asyncio import to_thread
    try:
        raw = await to_thread(CacMissionClient().catalogue,
                              q=str(params.get("q") or "").strip(),
                              category=str(params.get("category") or "").strip(),
                              stale=params.get("stale"))
        raw_items = [item for item in raw.get("items", []) if isinstance(item, dict)]
        items = [_summary_item(item) for item in raw_items]
        returned = items[:40]
        result = {
            "source": "Mission CAC catalogue",
            "retrieved_at": _utc_now(),
            "total_matching": raw.get("total", len(items)),
            "returned": len(returned),
            "applications": returned,
            "stale_count": sum(1 for item in raw_items if item.get("any_stale")),
            "independently_qualified_count": sum(
                1 for item in raw_items if item.get("independent_qualification") is not None),
            "declared_healthy_count": sum(
                1 for item in raw_items if item.get("declared_readiness") == "healthy"),
            "observed_healthy_count": sum(
                1 for item in raw_items if item.get("observed_readiness") == "healthy"),
            "unknown_readiness_count": sum(
                1 for item in raw_items if str(item.get("declared_readiness") or "unknown") == "unknown"),
            "unknown_declared_readiness_count": sum(
                1 for item in raw_items if str(item.get("declared_readiness") or "unknown") == "unknown"),
            "not_observed_count": sum(
                1 for item in raw_items if str(item.get("observed_state") or "") == "not_observed"),
            "duplicate_app_ids": raw.get("duplicate_app_ids", []),
            "observation_mode": raw.get("observation_mode"),
            "note": "Declared participation, declared readiness and independent qualification are separate. `declared_readiness` comes from the manifest; `observed_readiness` is the registered observation projection and may be cache-only. Unknown is not healthy. An absent stale/qualified flag means false.",
            "unknowns": ["Observed readiness may be cached; use the observation matrix or refresh for a live probe."],
        }
        if len(items) > len(returned):
            result["truncated"] = True
            result["narrowing_hint"] = "Filter by q/category/stale or call cac_application_detail for one app_id."
        result = _bounded(
            result,
            identity=[
                "source", "retrieved_at", "total_matching", "returned",
                "stale_count", "independently_qualified_count", "declared_healthy_count",
                "observed_healthy_count", "unknown_readiness_count",
                "unknown_declared_readiness_count",
                "not_observed_count", "observation_mode", "duplicate_app_ids", "note",
            ],
            hint="Filter by q/category/stale or request one application.",
        )
        if isinstance(result.get("applications"), list):
            result["returned"] = len(result["applications"])
        return result
    except CacClientError as exc:
        return exc.as_result()


@tool(ToolSpec(
    name="cac_ecosystem_summary", version="1.0.0",
    summary="Summarise CAC inventory coverage: inventoried projects, manifest participants and coverage percentage. Coverage is not a quality or health measure.",
    input_schema={"type": "object", "properties": {}, "additionalProperties": False},
    requires_services=["mission"], tags=["cac", "mission", "read-only"], timeout_s=30.0,
))
async def cac_ecosystem_summary(params: dict[str, Any]) -> dict[str, Any]:
    from asyncio import to_thread
    del params
    try:
        raw = await to_thread(CacMissionClient().summary)
        return {
            "source": "Mission CAC summary",
            "retrieved_at": _utc_now(),
            "available": bool(raw.get("available")),
            "inventoried_projects": raw.get("inventoried"),
            "cac_participants": raw.get("cac_participants"),
            "coverage_pct": raw.get("coverage_pct"),
            "applications_registered": raw.get("applications_registered"),
            "observation_coverage": raw.get("observation"),
            "coverage_definition": _text(raw.get("note"), 400),
            "unknowns": [
                "Coverage only measures readable CAC manifests; it does not measure quality, health or independent qualification.",
                "Observation coverage may be cache-only; use the observation matrix or refresh for live probes.",
            ],
            "note": _READ_NOTE,
        }
    except CacClientError as exc:
        return exc.as_result()


@tool(ToolSpec(
    name="cac_application_detail", version="1.0.0",
    summary="Read one CAC application's manifest declaration and its separate live Mission observation (registered HTTP/CLI/artifact/ledger/library/event mechanisms), plus qualification, capabilities, problems and dependencies. A mechanism failure is not an application failure; library identity is not process health.",
    input_schema={"type": "object", "properties": {
        "app_id": {"type": "string", "pattern": "^[A-Za-z0-9._-]{1,120}$", "description": "CAC application id from cac_list_applications, e.g. writer or worker."}},
        "required": ["app_id"], "additionalProperties": False},
    requires_services=["mission"], tags=["cac", "mission", "read-only"], timeout_s=30.0,
))
async def cac_application_detail(params: dict[str, Any]) -> dict[str, Any]:
    from asyncio import to_thread
    try:
        app_id = _require_app_id(params.get("app_id"))
        raw = await to_thread(CacMissionClient().application, app_id)
        representations = raw.get("representations") if isinstance(raw.get("representations"), dict) else {}
        declaration = representations.get("declaration") if isinstance(representations.get("declaration"), dict) else {}
        declaration_observation = (
            representations.get("observation") if isinstance(representations.get("observation"), dict) else {}
        )
        live_observation_raw = raw.get("observation") if isinstance(raw.get("observation"), dict) else {}
        live_observation = (_matrix_observation_view(live_observation_raw, include_dimensions=False)
                            if live_observation_raw else None)
        summary = raw.get("summary") if isinstance(raw.get("summary"), dict) else {}
        dims = declaration_observation.get("dimensions") if isinstance(declaration_observation.get("dimensions"), dict) else {}
        dimensions = {name: _dimension_view(dims.get(name)) for name in
                      ("infrastructure", "functional", "operational", "quality", "purpose")}
        apps = declaration.get("application") if isinstance(declaration.get("application"), dict) else {}
        capabilities = declaration.get("capabilities") if isinstance(declaration.get("capabilities"), list) else []
        views = raw.get("views") if isinstance(raw.get("views"), dict) else {}
        problems = views.get("problems") if isinstance(views.get("problems"), list) else []
        dependencies = views.get("dependencies") if isinstance(views.get("dependencies"), list) else []
        source = declaration_observation.get("source") if isinstance(declaration_observation.get("source"), dict) else {}
        declared_readiness = _text(declaration_observation.get("readiness"), 40) or "unknown"
        observed_readiness = _text(live_observation_raw.get("readiness"), 40) or "unknown"
        missing = [f"declared {name} observation is {dimensions[name]['status']}"
                   for name in dimensions if dimensions[name]["status"] == "unknown"]
        if dimensions and any(dimensions[name]["stale"] for name in dimensions):
            missing.append("One or more declared observations are stale and were downgraded to unknown.")
        if not live_observation:
            missing.append("Mission returned no live observation matrix row for this application.")
        elif observed_readiness == "unknown":
            missing.append("Observed readiness is unknown; library identity is not process health.")
        qualification = _qualification_view(representations.get("qualification"))
        if qualification["independent_level"] is None:
            missing.append("No independent qualification record.")
        if not capabilities:
            missing.append("No capabilities are declared.")
        result = {
            "source": "Mission CAC application detail",
            "retrieved_at": _utc_now(),
            "app_id": app_id,
            "name": _text(apps.get("name") or summary.get("name"), 160),
            "kind": _text(apps.get("kind") or summary.get("kind"), 60),
            "category": _text(apps.get("category") or summary.get("category"), 100),
            "purpose": _text(apps.get("purpose") or summary.get("purpose"), 180),
            "declared_participation": summary.get("declared_participation"),
            # These are deliberately separate representations: the manifest
            # declaration is not replaced by the live matrix observation.
            "declared_readiness": declared_readiness,
            "observed_readiness": observed_readiness,
            "observation_state": _text(live_observation_raw.get("state"), 40) or "not_observed",
            "live_observation": live_observation,
            "qualification": qualification,
            "readiness": declared_readiness,
            "any_stale": bool(declaration_observation.get("any_stale")),
            "dimensions": dimensions,
            "declared_source_observed_at": _text(source.get("observed_at"), 80),
            "declared_source_revision": _text(source.get("revision"), 80),
            "capabilities": [_capability_ref_view(cap) for cap in capabilities[:12]],
            "declared_capability_count": len(capabilities),
            "problems": [_problem_view(row) for row in problems[:2]],
            "dependencies": [
                {"name": _text(row.get("name"), 160), "kind": _text(row.get("kind"), 60),
                 "required": bool(row.get("required")), "status": _text(row.get("status"), 40),
                 "notes": _text(row.get("notes"), 180)}
                for row in dependencies[:2] if isinstance(row, dict)
            ],
            "missing_evidence": missing,
            "observation_note": (
                "Live observation comes from registered Mission mechanisms "
                "(HTTP/CLI/artifact/ledger/library/event). A mechanism failure is not an "
                "application failure, and library identity is not process health."
            ),
            "authority_note": _AUTHORITY_NOTE,
            "note": _READ_NOTE,
        }
        return _bounded(result, identity=["source", "retrieved_at", "app_id", "name",
                                          "declared_readiness", "observed_readiness",
                                          "observation_state", "live_observation", "qualification",
                                          "missing_evidence"],
                        hint="Request cac_observations for the current matrix row or cac_capabilities for declarations.")
    except CacClientError as exc:
        return exc.as_result()


@tool(ToolSpec(
    name="cac_capabilities", version="1.0.0",
    summary="Read declared CAC capabilities, optionally for one application, matching text and side-effect class. A declared capability is not permission to execute it.",
    input_schema={"type": "object", "properties": {
        "app_id": {"type": "string", "pattern": "^[A-Za-z0-9._-]{1,120}$", "description": "CAC application id from cac_list_applications, e.g. writer or worker."},
        "q": {"type": "string", "maxLength": 160},
        "side_effects": {"type": "string", "enum": list(_SIDE_EFFECTS)}},
        "additionalProperties": False},
    requires_services=["mission"], tags=["cac", "mission", "read-only"], timeout_s=30.0,
))
async def cac_capabilities(params: dict[str, Any]) -> dict[str, Any]:
    from asyncio import to_thread
    try:
        app_id = _require_app_id(params["app_id"]) if params.get("app_id") else ""
        side_effects = str(params.get("side_effects") or "")
        if side_effects and side_effects not in _SIDE_EFFECTS:
            raise CacClientError("CAC_INVALID_SIDE_EFFECT", "Unknown capability side_effects filter.")
        raw = await to_thread(CacMissionClient().capabilities, app_id=app_id,
                              q=str(params.get("q") or "").strip(), side_effects=side_effects)
        items = [_capability_view(item) for item in raw.get("items", []) if isinstance(item, dict)]
        # Preserve the owning application because the same capability label may
        # occur in more than one manifest.
        owners = [item for item in raw.get("items", []) if isinstance(item, dict)]
        for view, owner in zip(items, owners):
            view["app_id"] = _text(owner.get("app_id"), 120)
            view["app_name"] = _text(owner.get("app_name"), 160)
        returned = items[:25]
        result = {
            "source": "Mission CAC capabilities",
            "retrieved_at": _utc_now(),
            "total_matching": raw.get("total", len(items)),
            "returned": len(returned),
            "capabilities": returned,
            "authority_note": _AUTHORITY_NOTE,
            "note": "Capabilities are declarations from cultivation-app.json. operational_status 'source-inspected-only' is not a live health observation.",
            "unknowns": ["No capability has been independently executed or qualified by this read."],
        }
        if len(items) > len(returned):
            result["truncated"] = True
            result["narrowing_hint"] = "Narrow with app_id, q or side_effects."
        result = _bounded(result, identity=["source", "retrieved_at", "total_matching", "returned",
                                            "authority_note"],
                          hint="Narrow with app_id, q or side_effects.")
        if isinstance(result.get("capabilities"), list):
            result["returned"] = len(result["capabilities"])
        return result
    except CacClientError as exc:
        return exc.as_result()


@tool(ToolSpec(
    name="cac_observations", version="1.0.0",
    summary="Read Mission's observation matrix from registered mechanisms (HTTP/CLI/artifact/ledger/library/event) plus legacy HTTP probes and manifest declarations. Mechanism failure is not application failure; library identity is not process health.",
    input_schema={"type": "object", "properties": {
        "app_id": {"type": "string", "pattern": "^[A-Za-z0-9._-]{1,120}$", "description": "CAC application id from cac_list_applications, e.g. writer or worker."}},
        "additionalProperties": False},
    requires_services=["mission"], tags=["cac", "mission", "read-only"], timeout_s=35.0,
))
async def cac_observations(params: dict[str, Any]) -> dict[str, Any]:
    from asyncio import to_thread
    try:
        app_id = _require_app_id(params["app_id"]) if params.get("app_id") else ""
        raw = await to_thread(CacMissionClient(timeout=25.0).observations)
        observed_raw = raw.get("observed") if isinstance(raw.get("observed"), dict) else {}
        declared_raw = raw.get("declared") if isinstance(raw.get("declared"), dict) else {}
        matrix_raw = raw.get("matrix") if isinstance(raw.get("matrix"), list) else []
        matrix_rows = [row for row in matrix_raw if isinstance(row, dict)]
        matrix_by_id: dict[str, dict[str, Any]] = {}
        for row in matrix_rows:
            key = _text(row.get("app_id"), 120)
            if key:
                matrix_by_id[str(key).casefold()] = row
        observed_all: dict[str, dict[str, Any]] = {}
        for key, value in observed_raw.items():
            row = value if isinstance(value, dict) else {}
            payload = row.get("payload") if isinstance(row.get("payload"), dict) else {}
            observed_all[_text(key, 120)] = {
                "status": _text(row.get("status"), 40) or "unknown",
                "http_status": row.get("http_status"),
                "latency_ms": row.get("latency_ms"),
                "observed_at": _text(row.get("observed_at"), 80),
                "reason": _text(row.get("reason"), 200),
                "surface": _safe_ref(row.get("surface"), 120),
                "source": "on-demand loopback health probe",
                "payload_summary": {key: payload[key] for key in ("status", "version")
                                    if isinstance(payload.get(key), (str, int, float, bool))},
            }
        declared_all: dict[str, dict[str, Any]] = {}
        for key, value in declared_raw.items():
            row = value if isinstance(value, dict) else {}
            declared_all[_text(key, 120)] = {
                "readiness": _text(row.get("readiness"), 40) or "unknown",
                "any_stale": bool(row.get("any_stale")),
                "source": "manifest declaration",
                "observed_at": _text(row.get("observed_at"), 80),
            }

        def lookup(rows: dict[str, dict[str, Any]]) -> tuple[str, dict[str, Any]] | tuple[None, None]:
            if app_id in rows:
                return app_id, rows[app_id]
            match = next((key for key in rows if key.casefold() == app_id.casefold()), None)
            return (match, rows[match]) if match else (None, None)

        if app_id:
            observed_key, observed = lookup(observed_all)
            declared_key, declared = lookup(declared_all)
            matrix_row = matrix_by_id.get(app_id.casefold())
            if matrix_row is None and observed_key is None and declared_key is None:
                raise CacClientError("CAC_APP_NOT_FOUND",
                                     "The requested application is not present in Mission CAC observations.")
            live_view = _matrix_observation_view(matrix_row) if matrix_row else None
            observed_readiness = (
                str(live_view.get("readiness") if live_view else "")
                or (str(observed.get("status")) if observed else "unknown")
            )
            unknowns: list[str] = []
            if live_view is None:
                unknowns.append("Mission returned no observation-matrix row; only legacy probe/declaration data is available.")
            if observed_readiness == "unknown":
                unknowns.append("Observed readiness is unknown; library identity is not process health.")
            if live_view and live_view.get("errors"):
                unknowns.append("One or more observation mechanisms failed; this is not by itself an application failure.")
            if live_view and live_view.get("unsupported"):
                unknowns.append("Some dimensions are unsupported by the registered mechanisms.")
            result = {
                "source": "Mission CAC observations",
                "observed_at": _text(raw.get("observed_at"), 80),
                "retrieved_at": _utc_now(),
                "app_id": (live_view or {}).get("app_id") or observed_key or declared_key or app_id,
                "live_observation": live_view,
                "legacy_http_observation": observed,
                "declaration": declared,
                "declared_readiness": (declared or {}).get("readiness", "unknown"),
                "observed_readiness": observed_readiness,
                "observation_state": (live_view or {}).get("state", "not_observed"),
                "freshness": {
                    "state": (live_view or {}).get("state", "not_observed"),
                    "observed_at": (live_view or {}).get("observed_at") or _text(raw.get("observed_at"), 80),
                    "ttl_seconds": max(
                        [float((item.get("freshness") or {}).get("ttl_seconds"))
                         for item in ((live_view or {}).get("mechanisms") or [])
                         if isinstance(item, dict)
                         and isinstance((item.get("freshness") or {}).get("ttl_seconds"), (int, float))]
                        or [(raw.get("cache") if isinstance(raw.get("cache"), dict) else {}).get("ttl_seconds")]
                    ),
                    "cache_ttl_seconds": (raw.get("cache") if isinstance(raw.get("cache"), dict) else {}).get("ttl_seconds"),
                },
                "observation_note": (
                    "Live observation is assembled from registered Mission mechanisms "
                    "(HTTP/CLI/artifact/ledger/library/event). A mechanism failure is not an "
                    "application failure, and library identity is not process health."
                ),
                "note": "The live matrix is separate from the manifest declaration; stale or unknown evidence is not a current claim.",
                "unknowns": unknowns,
            }
        else:
            summary = raw.get("summary") if isinstance(raw.get("summary"), dict) else {}
            state_counts = summary.get("states") if isinstance(summary.get("states"), dict) else {}
            class_counts = summary.get("classifications") if isinstance(summary.get("classifications"), dict) else {}
            mechanism_counts = summary.get("mechanisms") if isinstance(summary.get("mechanisms"), dict) else {}
            app_rows: list[list[Any]] = []
            failures: list[dict[str, Any]] = []
            error_ids: list[str] = []
            seen_failures: set[tuple[str, str, str]] = set()
            unsupported_total = 0
            for row in matrix_rows:
                row_errors = [item for item in (row.get("errors") or []) if isinstance(item, dict)]
                mechanisms = [item for item in (row.get("mechanisms") or []) if isinstance(item, dict)]
                mechanism_errors = [item.get("error") for item in mechanisms if isinstance(item.get("error"), dict)]
                error_count = len(row_errors) + len(mechanism_errors)
                unsupported = [item for item in (row.get("unsupported") or []) if isinstance(item, dict)]
                unsupported_total += len(unsupported)
                app_id_text = _text(row.get("app_id"), 120)
                app_rows.append([
                    app_id_text,
                    _text(row.get("state"), 40) or "unknown",
                    _text(row.get("readiness"), 40) or "unknown",
                    bool(row.get("health_evidenced")),
                ])
                if error_count:
                    error_ids.append(app_id_text)
                for error in row_errors[:4]:
                    key = (str(row.get("app_id") or ""), str(error.get("mechanism") or ""),
                           str(error.get("detail") or ""))
                    if key not in seen_failures:
                        seen_failures.add(key)
                        failures.append({
                            "app_id": _text(row.get("app_id"), 120),
                            "mechanism": _text(error.get("mechanism"), 160),
                            "transport": _text(error.get("transport"), 40),
                            "kind": _text(error.get("kind"), 60),
                            "detail": _safe_ref(error.get("detail"), 160),
                        })
            app_rows.sort(key=lambda item: str(item[0]))
            healthy_ids = [item[0] for item in app_rows if item[2] == "healthy"]
            degraded_ids = [item[0] for item in app_rows if item[2] == "degraded"]
            health_evidenced_count = summary.get("health_evidenced_applications")
            health_coverage_pct = summary.get("health_coverage_pct")
            readiness_counts = {}
            for row in matrix_rows:
                key = str(row.get("readiness") or "unknown")
                readiness_counts[key] = readiness_counts.get(key, 0) + 1
            observed_count = summary.get("observed_applications", len(matrix_rows))
            eligible_count = summary.get("eligible_applications", len(matrix_rows))
            observation_coverage = f"{observed_count}/{eligible_count} ({summary.get('coverage_pct')}%)"
            health_coverage = f"{health_evidenced_count}/{eligible_count} ({health_coverage_pct}%)"
            environment_condition = {
                "observed": observed_count,
                "healthy": readiness_counts.get("healthy", 0),
                "degraded": readiness_counts.get("degraded", 0),
                "unknown": readiness_counts.get("unknown", 0),
                "health_evidenced": health_evidenced_count,
                "mechanism_failure_applications": len(error_ids),
                "unsupported_applications": summary.get("applications_with_unsupported_dimensions"),
                "summary": (
                    f"{observed_count} observed; {readiness_counts.get('healthy', 0)} healthy, "
                    f"{readiness_counts.get('degraded', 0)} degraded, "
                    f"{readiness_counts.get('unknown', 0)} unknown; "
                    f"{len(error_ids)} with mechanism errors; health evidence {health_coverage}"
                ),
            }
            result = {
                "source": "Mission CAC observations",
                "observed_at": _text(raw.get("observed_at"), 80),
                "retrieved_at": _utc_now(),
                "coverage": {
                    "eligible_applications": summary.get("eligible_applications"),
                    "observed_applications": summary.get("observed_applications"),
                    "coverage_pct": summary.get("coverage_pct"),
                    "health_evidenced_applications": summary.get("health_evidenced_applications"),
                    "health_coverage_pct": summary.get("health_coverage_pct"),
                    "states": state_counts,
                    "classifications": class_counts,
                    "mechanisms": mechanism_counts,
                    "applications_with_errors": summary.get("applications_with_errors"),
                    "applications_with_unsupported_dimensions": summary.get(
                        "applications_with_unsupported_dimensions"),
                    "unsupported_entries": unsupported_total,
                },
                "observation_coverage": observation_coverage,
                "health_evidenced_coverage": health_coverage,
                "environment_condition": environment_condition,
                "freshness": {
                    "state": "mixed",
                    "observed_at": _text(raw.get("observed_at"), 80),
                    "ttl_seconds": (raw.get("cache") if isinstance(raw.get("cache"), dict) else {}).get("ttl_seconds"),
                    "cache_ttl_seconds": (raw.get("cache") if isinstance(raw.get("cache"), dict) else {}).get("ttl_seconds"),
                },
                "applications_columns": ["app_id", "state", "readiness", "health_evidenced"],
                "applications": app_rows,
                "healthy_app_ids": healthy_ids,
                "degraded_app_ids": degraded_ids,
                "error_app_ids": error_ids,
                "mechanism_failures": failures[:12],
                "observation_note": (
                    "Observed via registered Mission mechanisms (HTTP/CLI/artifact/ledger/library/event); "
                    "mechanism failure is not application failure, library identity is not process health, "
                    "and observation coverage is not health coverage."
                ),
            }
        return _bounded(result, identity=["source", "observed_at", "retrieved_at", "app_id",
                                          "live_observation", "coverage", "observation_coverage",
                                          "health_evidenced_coverage", "environment_condition",
                                          "freshness", "applications", "healthy_app_ids", "degraded_app_ids",
                                          "mechanism_failures", "declaration", "observation_note",
                                          "note"],
                        hint="Request one app_id for its full mechanism row.")
    except CacClientError as exc:
        return exc.as_result()


@tool(ToolSpec(
    name="cac_dependencies", version="1.0.0",
    summary="Read declared CAC dependency edges, optionally for one app_id, in both directions. Edges are declared in manifests and are not independently verified.",
    input_schema={"type": "object", "properties": {
        "app_id": {"type": "string", "pattern": "^[A-Za-z0-9._-]{1,120}$", "description": "CAC application id from cac_list_applications, e.g. writer or worker."}},
        "additionalProperties": False},
    requires_services=["mission"], tags=["cac", "mission", "read-only"], timeout_s=30.0,
))
async def cac_dependencies(params: dict[str, Any]) -> dict[str, Any]:
    from asyncio import to_thread
    try:
        app_id = _require_app_id(params["app_id"]) if params.get("app_id") else ""
        raw = await to_thread(CacMissionClient().dependencies)
        edges = [row for row in (raw.get("edges") or []) if isinstance(row, dict)]
        nodes = [row for row in (raw.get("nodes") or []) if isinstance(row, dict)]
        if app_id:
            needle = app_id.casefold()
            outgoing = [edge for edge in edges if str(edge.get("from") or "").casefold() == needle]
            incoming = [edge for edge in edges if str(edge.get("to") or "").casefold() == needle]
            known = any(str(row.get("app_id") or "").casefold() == needle for row in nodes) or outgoing or incoming
            if not known:
                raise CacClientError("CAC_APP_NOT_FOUND",
                                     "The requested application has no CAC dependency record.")
            result = {
                "source": "Mission CAC dependencies",
                "retrieved_at": _utc_now(),
                "app_id": app_id,
                "depends_on": [_dependency_edge_view(edge, direction="outgoing") for edge in outgoing[:20]],
                "depended_on_by": [_dependency_edge_view(edge, direction="incoming") for edge in incoming[:20]],
                "declared_outgoing_count": len(outgoing),
                "declared_incoming_count": len(incoming),
                "provenance": "Declared in cultivation-app.json health.dependencies/events. None is independently verified by this read.",
                "unknowns": ["A declared dependency edge is not proof of a live runtime dependency."],
                "note": _READ_NOTE,
            }
            if len(outgoing) > 20 or len(incoming) > 20:
                result["truncated"] = True
                result["narrowing_hint"] = "The graph is bounded; request another app_id for its local edges."
        else:
            result = {
                "source": "Mission CAC dependencies",
                "retrieved_at": _utc_now(),
                "nodes": [{"app_id": _text(row.get("app_id"), 120), "name": _text(row.get("name"), 160),
                           "category": _text(row.get("category"), 100)} for row in nodes[:40]],
                "edges": [{"from": _text(row.get("from"), 120), "to": _text(row.get("to"), 160),
                           "kind": _text(row.get("kind"), 60), "required": bool(row.get("required")),
                           "status": _text(row.get("status"), 40)} for row in edges[:30]],
                "declared_edge_count": raw.get("declared", len(edges)),
                "verified_edge_count": 0,
                "cycles": raw.get("cycles", []),
                "missing_required": [_dependency_edge_view(edge, direction="outgoing")
                                     for edge in (raw.get("missing_required") or [])[:8]
                                     if isinstance(edge, dict)],
                "provenance": "Declared in cultivation-app.json; none independently verified.",
                "unknowns": ["Declared edges do not prove live runtime dependencies."],
                "note": _READ_NOTE,
            }
            if len(edges) > 30 or len(nodes) > 40:
                result["truncated"] = True
                result["narrowing_hint"] = "Request one app_id for its dependency neighbourhood."
        return _bounded(result, identity=["source", "retrieved_at", "app_id", "declared_edge_count",
                                          "verified_edge_count", "provenance", "note"],
                        hint="Request one app_id for its dependency neighbourhood.")
    except CacClientError as exc:
        return exc.as_result()


@tool(ToolSpec(
    name="cac_query", version="1.0.0",
    summary="Run one deterministic CAC query: available, stale, blockers, qualified, governed or capability. Missing facts stay unknown; declarations never authorize execution.",
    input_schema={"type": "object", "properties": {
        "kind": {"type": "string", "enum": sorted(_QUERY_KINDS)},
        "q": {"type": "string", "maxLength": 160}},
        "required": ["kind"], "additionalProperties": False},
    requires_services=["mission"], tags=["cac", "mission", "read-only"], timeout_s=30.0,
))
async def cac_query(params: dict[str, Any]) -> dict[str, Any]:
    from asyncio import to_thread
    try:
        kind = str(params.get("kind") or "")
        if kind not in _QUERY_KINDS:
            raise CacClientError("CAC_QUERY_KIND_INVALID",
                                 "kind must be available, stale, blockers, qualified, governed or capability.")
        q = str(params.get("q") or "").strip()
        raw = await to_thread(CacMissionClient().query, kind, q)
        results: list[dict[str, Any]] = []
        for row in (raw.get("results") or [])[:30]:
            if not isinstance(row, dict):
                continue
            if kind in {"available", "stale", "qualified"}:
                results.append(_summary_item(row))
            elif kind == "blockers":
                results.append({
                    "app_id": _text(row.get("app_id"), 120),
                    "problems": [_problem_view(item) for item in (row.get("problems") or [])[:6]],
                    "declared_blockers": [_text(item, 300) for item in (row.get("declared_blockers") or [])[:6]
                                          if isinstance(item, (str, dict))],
                })
            elif kind == "governed":
                results.append({
                    "app_id": _text(row.get("app_id"), 120),
                    "capability": _text(row.get("capability"), 160),
                    "side_effects": _text(row.get("side_effects"), 40),
                    "requires_approval": True,
                    "execution_authorized": False,
                })
            else:
                results.append({
                    "app_id": _text(row.get("app_id"), 120),
                    "capability": _text(row.get("capability"), 160),
                    "side_effects": _text(row.get("side_effects"), 40),
                    "read_only": row.get("read_only"),
                    "execution_authorized": False,
                })
        result = {
            "source": "Mission CAC deterministic query",
            "retrieved_at": _utc_now(),
            "kind": kind,
            "question": q,
            "answer": _text(raw.get("answer"), 500),
            "total_results": len(raw.get("results") or []),
            "returned": len(results),
            "results": results,
            "unknowns": [_text(item, 300) for item in (raw.get("unknowns") or [])[:8]
                         if isinstance(item, str)],
            "provenance": _text(raw.get("provenance"), 300),
            "note": "No model call, inference or execution is performed by this query. Declarations never authorize execution.",
        }
        if kind == "available":
            result["interpretation"] = "This kind reads declared observation readiness, not the live mechanism matrix. Use cac_observations for observed readiness and mechanism failures."
        if kind == "qualified":
            result["interpretation"] = "An empty result means no stored independent qualification, not that the application is unbuilt."
        if kind in {"governed", "capability"}:
            result["authority_note"] = _AUTHORITY_NOTE
        if len(raw.get("results") or []) > len(results):
            result["truncated"] = True
            result["narrowing_hint"] = "Narrow q or request one app_id through cac_capabilities/cac_blockers."
        result = _bounded(result, identity=["source", "retrieved_at", "kind", "question", "answer",
                                            "total_results", "returned", "unknowns", "note"],
                          hint="Narrow q or request one app_id through a focused CAC tool.")
        if isinstance(result.get("results"), list):
            result["returned"] = len(result["results"])
        return result
    except CacClientError as exc:
        return exc.as_result()


@tool(ToolSpec(
    name="cac_blockers", version="1.0.0",
    summary="Read current reported problems and declared blockers for one CAC application. No repair is attempted or authorized.",
    input_schema={"type": "object", "properties": {
        "app_id": {"type": "string", "pattern": "^[A-Za-z0-9._-]{1,120}$", "description": "CAC application id from cac_list_applications, e.g. writer or worker."}},
        "required": ["app_id"], "additionalProperties": False},
    requires_services=["mission"], tags=["cac", "mission", "read-only"], timeout_s=30.0,
))
async def cac_blockers(params: dict[str, Any]) -> dict[str, Any]:
    from asyncio import to_thread
    try:
        app_id = _require_app_id(params.get("app_id"))
        raw = await to_thread(CacMissionClient().blockers, app_id)
        problems = [_problem_view(row) for row in (raw.get("problems") or [])[:10]]
        declared = [_text(item, 300) for item in (raw.get("declared_blockers") or [])[:10]
                    if isinstance(item, str)]
        result = {
            "source": "Mission CAC blockers",
            "retrieved_at": _utc_now(),
            "app_id": app_id,
            "problems": problems,
            "declared_blockers": declared,
            "problem_count": len(raw.get("problems") or []),
            "declared_blocker_count": len(raw.get("declared_blockers") or []),
            "unknowns": [] if problems or declared else ["No blocker is recorded; this is not proof that the application works."],
            "note": "Blockers are declared or observed facts, not inferred. No repair was attempted; this tool has no execution authority.",
            "authority_note": _AUTHORITY_NOTE,
        }
        return _bounded(result, identity=["source", "retrieved_at", "app_id", "problem_count",
                                          "declared_blocker_count", "unknowns", "note"],
                        hint="Request another app_id or use cac_query kind=blockers.")
    except CacClientError as exc:
        return exc.as_result()


@tool(ToolSpec(
    name="cac_qualifications", version="1.0.0",
    summary="Read stored CAC capability qualification records and their separate current applicability. A stored accepted decision is not automatically current; a qualification never grants execution authorisation.",
    input_schema={"type": "object", "properties": {
        "app_id": {"type": "string", "pattern": "^[A-Za-z0-9._-]{1,120}$"},
        "capability_id": {"type": "string", "pattern": "^[A-Za-z0-9][A-Za-z0-9._-]{0,159}$"},
        "lifecycle": {"type": "string", "enum": sorted(_QUALIFICATION_LIFECYCLES)},
        "applicability": {"type": "string", "enum": sorted(_QUALIFICATION_STATES)},
        "limit": {"type": "integer", "minimum": 1, "maximum": 25}},
        "additionalProperties": False},
    requires_services=["mission"], tags=["cac", "mission", "read-only", "qualification"], timeout_s=30.0,
))
async def cac_qualifications(params: dict[str, Any]) -> dict[str, Any]:
    from asyncio import to_thread
    try:
        app_id = _require_app_id(params["app_id"]) if params.get("app_id") else ""
        capability_id = (
            _require_capability_id(params["capability_id"])
            if params.get("capability_id") else ""
        )
        lifecycle = str(params.get("lifecycle") or "")
        applicability = str(params.get("applicability") or "")
        if lifecycle and lifecycle not in _QUALIFICATION_LIFECYCLES:
            raise CacClientError("CAC_INVALID_LIFECYCLE", "Unknown qualification lifecycle filter.")
        if applicability and applicability not in _QUALIFICATION_STATES:
            raise CacClientError("CAC_INVALID_APPLICABILITY", "Unknown qualification applicability filter.")
        limit = max(1, min(int(params.get("limit") or 20), 25))
        client = CacMissionClient()
        raw = await to_thread(
            client.qualifications,
            app_id=app_id, capability_id=capability_id,
            lifecycle=lifecycle, applicability=applicability, limit=limit,
        )
        try:
            summary = await to_thread(client.qualification_summary)
        except CacClientError:
            summary = {}
        rows = [row for row in (raw.get("items") or []) if isinstance(row, dict)]
        items = [_qualification_compact_view(row) for row in rows[:limit]]
        state_counts: dict[str, int] = {}
        for row in rows:
            state = str((row.get("applicability") or {}).get("state") or "not_qualified")
            state_counts[state] = state_counts.get(state, 0) + 1
        result = {
            "source": "Mission CAC qualification records",
            "retrieved_at": _utc_now(),
            "total_matching": raw.get("total", len(rows)),
            "returned": len(items),
            "qualifications": items,
            "state_counts": state_counts,
            "state_counts_basis": "returned_record_versions",
            "record_count": len(rows),
            "qualification_count": len({row.get("qualification_id") for row in rows if row.get("qualification_id")}),
            "capability_count": len({
                f"{row.get('app_id')}:{row.get('capability_id')}"
                for row in rows if row.get("app_id") and row.get("capability_id")
            }),
            "authoritative_capability_counts": {
                "declared_capabilities": summary.get("declared_capabilities"),
                "qualified_current": summary.get("qualified_current"),
                "unqualified_capabilities": summary.get("unqualified"),
                "qualified_current_provisional": summary.get("qualified_current_provisional"),
            },
            "authority_enforcement": "local_operator_allowlist",
            "reviewer_independence_enforcement": "procedural_attestation",
            "write_surface": "operator_cli_only",
            "qualification_note": (
                "A stored accepted decision is separate from current applicability. "
                "Only current means the record still matches expiry, authority, evidence, "
                "manifest scope, implementation fingerprint and the appropriate identity: "
                "runtime identity for a running service, invocation identity for a CLI/library capability. "
                "state_counts counts returned record versions, not capabilities; use "
                "authoritative_capability_counts for capability totals."
            ),
            "authority_note": _AUTHORITY_NOTE,
            "note": "Read-only. No approval, transition, repair or execution was performed by this tool.",
            "execution_authorized": False,
        }
        if len(rows) > len(items):
            result["truncated"] = True
            result["narrowing_hint"] = "Narrow by app_id/capability_id/lifecycle/applicability."
        return _bounded(
            result,
            identity=["source", "retrieved_at", "total_matching", "returned",
                      "state_counts", "state_counts_basis", "record_count",
                      "qualification_count", "capability_count",
                      "authoritative_capability_counts", "qualification_note",
                      "authority_note", "note", "execution_authorized"],
            hint="Narrow by app_id/capability_id/lifecycle/applicability.",
        )
    except CacClientError as exc:
        return exc.as_result()


@tool(ToolSpec(
    name="cac_qualification_detail", version="1.0.0",
    summary="Read one CAC qualification record version: tested implementation and fingerprints, scope, tests, evidence, reviewer, authority, limitations, invalidation conditions and audit history. Qualification is not execution authorisation.",
    input_schema={"type": "object", "properties": {
        "record_id": {"type": "string", "pattern": "^cqr_[0-9a-f]{32}$",
                      "description": "CAC qualification record id from cac_qualifications."}},
        "required": ["record_id"], "additionalProperties": False},
    requires_services=["mission"], tags=["cac", "mission", "read-only", "qualification"], timeout_s=30.0,
))
async def cac_qualification_detail(params: dict[str, Any]) -> dict[str, Any]:
    from asyncio import to_thread
    try:
        record_id = _require_record_id(params.get("record_id"))
        raw = await to_thread(CacMissionClient().qualification, record_id)
        record = raw.get("record") if isinstance(raw.get("record"), dict) else {}
        applicability = record.get("applicability") if isinstance(record.get("applicability"), dict) else {}
        evidence_rows = [row for row in (record.get("evidence_rows") or []) if isinstance(row, dict)]
        events = [row for row in (record.get("events") or []) if isinstance(row, dict)]
        tests = [row for row in (record.get("test_results") or [])[:12] if isinstance(row, dict)]
        result = {
            "source": "Mission CAC qualification record",
            "retrieved_at": _utc_now(),
            "record_id": _text(record.get("record_id"), 80),
            "qualification_id": _text(record.get("qualification_id"), 100),
            "version": record.get("version"),
            "app_id": _text(record.get("app_id"), 120),
            "capability": _text(record.get("capability") or
                                f"{record.get('app_id')}:{record.get('capability_id')}", 180),
            "lifecycle_status": _text(record.get("lifecycle_status"), 40),
            "decision": _text(record.get("decision"), 40),
            "applicability": _text(applicability.get("state"), 40) or "not_qualified",
            "applicability_reasons": [_reason_view(row) for row in (applicability.get("reasons") or [])[:8]
                                      if isinstance(row, dict)],
            "checked_at": _text(applicability.get("checked_at"), 80),
            "qualification_scope": _text(record.get("qualification_scope"), 1000),
            "participation_level": record.get("participation_level"),
            "tested_implementation": _tested_implementation_view(record),
            "test_environment": _text(record.get("test_environment"), 500),
            "test_procedure": _text(record.get("test_procedure"), 900),
            "tests": [{
                "name": _text(row.get("name"), 160),
                "kind": _text(row.get("kind"), 60),
                "passed": bool(row.get("passed")),
                "expected": _text(row.get("expected"), 220),
                "actual": _text(row.get("actual"), 220),
            } for row in tests],
            "evidence": [{
                "kind": _text(row.get("kind"), 60),
                "ref": _safe_ref(row.get("ref"), 220),
                "fingerprint": _text(row.get("fingerprint"), 100),
                "verified": bool(row.get("verified")),
                "detail": _text(row.get("detail"), 220),
            } for row in evidence_rows[:20]],
            "evidence_verification": {
                "ok": bool((record.get("evidence_verification") or {}).get("ok")),
                "verified": (record.get("evidence_verification") or {}).get("verified"),
                "declared_only": (record.get("evidence_verification") or {}).get("declared_only"),
                "unavailable": [
                    {"ref": _safe_ref(item.get("ref"), 160), "reason": _text(item.get("reason"), 160)}
                    for item in ((record.get("evidence_verification") or {}).get("unavailable") or [])[:6]
                    if isinstance(item, dict)
                ],
                "mismatched": [
                    {"ref": _safe_ref(item.get("ref"), 160)}
                    for item in ((record.get("evidence_verification") or {}).get("mismatched") or [])[:6]
                    if isinstance(item, dict)
                ],
            },
            "reviewer": _reviewer_view(record),
            "authority": _authority_view(record),
            "decided_at": _text(record.get("decided_at"), 80),
            "expires_at": _text(record.get("expires_at"), 80),
            "re_evaluate_at": _text(record.get("re_evaluate_at"), 80),
            "limitations": [_text(item, 300) for item in (record.get("limitations") or [])[:10]
                            if isinstance(item, str)],
            "invalidation_conditions": [_text(item, 300)
                                        for item in (record.get("invalidation_conditions") or [])[:10]
                                        if isinstance(item, str)],
            "supersedes_record_id": _text(record.get("supersedes_record_id"), 80),
            "superseded_by_record_id": _text(record.get("superseded_by_record_id"), 80),
            "revokes_record_id": _text(record.get("revokes_record_id"), 80),
            "revoked_by_record_id": _text(record.get("revoked_by_record_id"), 80),
            "events": [{
                "action": _text(row.get("action"), 60),
                "from_status": _text(row.get("from_status"), 40),
                "to_status": _text(row.get("to_status"), 40),
                "actor": _text(row.get("actor"), 120),
                "authority_id": _text(row.get("authority_id"), 160),
                "reviewer_id": _text(row.get("reviewer_id"), 160),
                "reason": _text(row.get("reason"), 300),
                "created_at": _text(row.get("created_at"), 80),
            } for row in events[-12:]],
            "qualification_note": (
                "The stored decision is separate from current applicability. Running services "
                "are compared to tested runtime identity; CLI/library capabilities are compared "
                "to tested invocation identity (executable/interpreter/package/artifact), never a "
                "fabricated runtime. A qualification never grants execution authorisation."
            ),
            "execution_authorized": False,
            "grants_execution_authorization": False,
        }
        return _bounded(
            result,
            identity=["source", "retrieved_at", "record_id", "qualification_id", "version",
                      "app_id", "capability", "lifecycle_status", "decision", "applicability",
                      "applicability_reasons", "tested_implementation", "evidence",
                      "evidence_verification", "reviewer", "authority", "limitations",
                      "invalidation_conditions", "events", "qualification_note",
                      "execution_authorized"],
            hint="Request a single record id; this tool returns one record version.",
        )
    except CacClientError as exc:
        return exc.as_result()


@tool(ToolSpec(
    name="cac_capability_qualification", version="1.0.0",
    summary="Read the current qualification state for one exact capability: tested implementation, runtime or invocation identity, applicability, expiry, reviewer, authority, scope, limitations, why unqualified and what evidence would be needed. Qualification never authorises execution.",
    input_schema={"type": "object", "properties": {
        "app_id": {"type": "string", "pattern": "^[A-Za-z0-9._-]{1,120}$",
                   "description": "CAC application id from cac_list_applications."},
        "capability_id": {"type": "string", "pattern": "^[A-Za-z0-9][A-Za-z0-9._-]{0,159}$",
                          "description": "Declared capability id, without the app prefix."}},
        "required": ["app_id", "capability_id"], "additionalProperties": False},
    requires_services=["mission"], tags=["cac", "mission", "read-only", "qualification"], timeout_s=30.0,
))
async def cac_capability_qualification(params: dict[str, Any]) -> dict[str, Any]:
    from asyncio import to_thread
    try:
        app_id = _require_app_id(params.get("app_id"))
        capability_id = _require_capability_id(params.get("capability_id"))
        raw = await to_thread(
            CacMissionClient().capability_qualification, app_id, capability_id
        )
        current = raw.get("current") if isinstance(raw.get("current"), dict) else {}
        record = raw.get("record") if isinstance(raw.get("record"), dict) else {}
        history = [row for row in (raw.get("history") or []) if isinstance(row, dict)]
        result = {
            "source": "Mission CAC capability qualification",
            "retrieved_at": _utc_now(),
            "app_id": app_id,
            "capability_id": capability_id,
            "capability": f"{app_id}:{capability_id}",
            "state": _text(current.get("state"), 40) or "not_qualified",
            "current": {
                "record_id": _text(current.get("record_id"), 80),
                "qualification_id": _text(current.get("qualification_id"), 100),
                "lifecycle_status": _text(current.get("lifecycle_status"), 40),
                "decision": _text(current.get("decision"), 40),
                "reasons": [_reason_view(row) for row in (current.get("reasons") or [])[:8]
                            if isinstance(row, dict)],
                "tested_implementation": (
                    _tested_implementation_view(current.get("tested_implementation"))
                    if isinstance(current.get("tested_implementation"), dict)
                    else _tested_implementation_view(record)
                ),
                "reviewer": _reviewer_view(current.get("reviewer") if isinstance(current.get("reviewer"), dict) else record),
                "authority": _authority_view(current.get("authority") if isinstance(current.get("authority"), dict) else record),
                "expires_at": _text(record.get("expires_at"), 80),
                "re_evaluate_at": _text(record.get("re_evaluate_at"), 80),
                "limitations": [_text(item, 240) for item in (record.get("limitations") or [])[:8]
                                if isinstance(item, str)],
                "invalidation_conditions": [
                    _text(item, 240) for item in (record.get("invalidation_conditions") or [])[:8]
                    if isinstance(item, str)
                ],
                "superseded_by_record_id": _text(record.get("superseded_by_record_id"), 80),
                "revoked_by_record_id": _text(record.get("revoked_by_record_id"), 80),
            },
            "history_count": len(history),
            "history": [_qualification_history_view(row) for row in history[:8]],
            "why_unqualified": [_reason_view(row) for row in (raw.get("why_unqualified") or [])[:10]
                                if isinstance(row, dict)],
            "evidence_needed": [_text(item, 320) for item in (raw.get("evidence_needed") or [])[:10]
                                if isinstance(item, str)],
            "qualification_note": (
                "Only current means the record is accepted and still matches expiry, authority, "
                "evidence, manifest scope and observed implementation identity. Stored acceptance "
                "alone is not current. Qualification never grants execution authorisation."
            ),
            "authority_note": _AUTHORITY_NOTE,
            "execution_authorized": False,
            "grants_execution_authorization": False,
        }
        return _bounded(
            result,
            identity=["source", "retrieved_at", "app_id", "capability_id", "state",
                      "current", "why_unqualified", "evidence_needed",
                      "qualification_note", "authority_note", "execution_authorized"],
            hint="Request one exact capability; ask cac_unqualified_capabilities for the ecosystem list.",
        )
    except CacClientError as exc:
        return exc.as_result()


@tool(ToolSpec(
    name="cac_unqualified_capabilities", version="1.0.0",
    summary="List declared CAC capabilities without a current qualification, with why they are unqualified and the evidence a qualification record would need. Manifest claims and health observations never qualify a capability.",
    input_schema={"type": "object", "properties": {
        "limit": {"type": "integer", "minimum": 1, "maximum": 40}},
        "additionalProperties": False},
    requires_services=["mission"], tags=["cac", "mission", "read-only", "qualification"], timeout_s=30.0,
))
async def cac_unqualified_capabilities(params: dict[str, Any]) -> dict[str, Any]:
    from asyncio import to_thread
    try:
        limit = max(1, min(int(params.get("limit") or 20), 40))
        raw = await to_thread(CacMissionClient().unqualified_capabilities)
        rows = [row for row in (raw.get("items") or []) if isinstance(row, dict)]
        items = [{
            "capability": _text(row.get("capability"), 180) or
                          f"{row.get('app_id')}:{row.get('capability_id')}",
            "app_id": _text(row.get("app_id"), 120),
            "capability_id": _text(row.get("capability_id"), 160),
            "declared_participation": row.get("declared_participation"),
            "state": _text(row.get("state"), 40) or "not_qualified",
            "reasons": [_reason_view(reason) for reason in (row.get("reasons") or [])[:5]
                        if isinstance(reason, dict)],
            "evidence_needed": [_text(item, 300) for item in (row.get("evidence_needed") or [])[:5]
                                if isinstance(item, str)],
            "execution_authorized": False,
        } for row in rows[:limit]]
        result = {
            "source": "Mission CAC unqualified capabilities",
            "retrieved_at": _utc_now(),
            "declared_capabilities": raw.get("declared_capabilities"),
            "unqualified": raw.get("unqualified", len(rows)),
            "returned": len(items),
            "capabilities": items,
            "note": (
                "Unqualified means no accepted, currently applicable capability-specific "
                "qualification record. App-wide, manifest, conformance and health claims do not qualify."
            ),
            "execution_authorized": False,
        }
        if len(rows) > len(items):
            result["truncated"] = True
            result["narrowing_hint"] = "Use cac_capability_qualification for one app_id/capability_id."
        return _bounded(
            result,
            identity=["source", "retrieved_at", "declared_capabilities", "unqualified",
                      "returned", "note", "execution_authorized"],
            hint="Use cac_capability_qualification for one app_id/capability_id.",
        )
    except CacClientError as exc:
        return exc.as_result()


__all__ = [
    "CacClientError",
    "CacMissionClient",
    "configure_cac_context",
    "cac_list_applications",
    "cac_ecosystem_summary",
    "cac_application_detail",
    "cac_capabilities",
    "cac_observations",
    "cac_dependencies",
    "cac_query",
    "cac_blockers",
    "cac_qualifications",
    "cac_qualification_detail",
    "cac_capability_qualification",
    "cac_unqualified_capabilities",
]


# ---------------------------------------------------------------------------
# CAC-06C-03: explicitly configured governed read-only pilot capability.
# The model cannot choose the caller, authority, approval reference or endpoint.
# ---------------------------------------------------------------------------

_PILOT_CAPABILITIES = {
    "check:check.capabilities": ("check", "check.capabilities"),
    "cultivation:cultivation.describe": ("cultivation", "cultivation.describe"),
    "cultivation:cultivation.conformance": ("cultivation", "cultivation.conformance"),
}


def _pilot_config() -> dict[str, str]:
    return {
        "enabled": os.environ.get("MC_CAC_PILOT_ENABLED", ""),
        "token": os.environ.get("MC_CAC_CALLER_TOKEN", ""),
        "authority_id": os.environ.get("MC_CAC_PILOT_AUTHORITY_ID", ""),
        "approval_ref": os.environ.get("MC_CAC_PILOT_APPROVAL_REF", ""),
        "manifest_path": os.environ.get("MC_CAC_PILOT_MANIFEST_PATH", ""),
    }


@tool(ToolSpec(
    name="governed_pilot_capability", version="1.0.0",
    summary=("Invoke one explicitly pre-authorised read-only pilot capability through Mission's "
             "governed preflight and execution path. Disabled unless the operator configures a "
             "caller token, authority and approval reference. The model cannot choose permissions."),
    input_schema={
        "type": "object",
        "properties": {
            "capability": {"type": "string", "enum": sorted(_PILOT_CAPABILITIES)},
        },
        "required": ["capability"],
        "additionalProperties": False,
    },
    requires_services=["mission"], tags=["governed", "pilot", "read-only"], timeout_s=120.0,
))
async def governed_pilot_capability(params: dict[str, Any]) -> dict[str, Any]:
    from asyncio import to_thread

    config = _pilot_config()
    capability = str(params.get("capability") or "")
    if capability not in _PILOT_CAPABILITIES:
        return {"available": False, "code": "PILOT_CAPABILITY_NOT_ALLOWED", "execution_authorized": False}
    if config["enabled"] != "1" or not config["token"] or not config["authority_id"] or not config["approval_ref"]:
        return {
            "available": False,
            "code": "PILOT_NOT_CONFIGURED",
            "message": "Governed pilot execution is disabled until the operator configures token, authority and approval.",
            "execution_authorized": False,
        }
    app_id, capability_id = _PILOT_CAPABILITIES[capability]
    inputs: dict[str, Any] = {}
    if capability == "cultivation:cultivation.describe":
        if not config["manifest_path"]:
            return {
                "available": False,
                "code": "PILOT_INPUT_REQUIRED",
                "message": "The operator must configure MC_CAC_PILOT_MANIFEST_PATH for describe.",
                "execution_authorized": False,
            }
        inputs["manifest_path"] = config["manifest_path"]

    def invoke() -> dict[str, Any]:
        base = _base_url(dict(_MISSION_CONFIG))
        body = {
            "request_id": "stephanie-pilot-" + _utc_now().replace(":", "").replace("-", "").replace(".", ""),
            "app_id": app_id,
            "capability_id": capability_id,
            "inputs": inputs,
            "authority_id": config["authority_id"],
            "approval_ref": config["approval_ref"],
            "timeout_seconds": 30,
            "max_output_bytes": 200000,
        }
        headers = {"Authorization": "Bearer " + config["token"]}
        with httpx.Client(timeout=60.0, trust_env=False, follow_redirects=False) as client:
            with client.stream("POST", base + "/api/cac/invocations/preflight", json=body, headers=headers) as response:
                raw = _read_json(response)
            if raw.get("status") != "preflight_passed":
                return {
                    "available": True,
                    "executed": False,
                    "preflight": {
                        "status": raw.get("status"),
                        "reason": (raw.get("decision") or {}).get("reason"),
                    },
                    "execution_authorized": False,
                }
            invocation_id = str(raw.get("invocation_id") or "")
            if not invocation_id:
                return {"available": False, "code": "PILOT_PREFLIGHT_INVALID", "execution_authorized": False}
            with client.stream(
                "POST", base + f"/api/cac/invocations/{quote(invocation_id, safe='')}/execute",
                headers=headers,
            ) as response:
                completed = _read_json(response)
        execution = completed.get("execution") or {}
        return {
            "available": True,
            "executed": True,
            "capability": capability,
            "invocation_id": invocation_id,
            "status": completed.get("status"),
            "output_digest": completed.get("output_digest"),
            "isolation": execution.get("isolation"),
            "error": completed.get("error"),
            "execution_authorized": False,
            "note": "Governed read-only pilot execution. Qualification and authority remain separate.",
        }

    try:
        return await to_thread(invoke)
    except (CacClientError, httpx.HTTPError, ValueError) as exc:
        return {
            "available": False,
            "code": "PILOT_EXECUTION_FAILED",
            "message": type(exc).__name__,
            "execution_authorized": False,
        }


def _read_json(response: httpx.Response) -> dict[str, Any]:
    chunks = bytearray()
    for chunk in response.iter_bytes():
        chunks.extend(chunk)
        if len(chunks) > _MAX_RESPONSE_BYTES:
            raise CacClientError("CAC_RESPONSE_TOO_LARGE", "Mission response exceeded the size bound.")
    try:
        value = json.loads(chunks.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise CacClientError("CAC_RESPONSE_INVALID", "Mission response was not valid JSON.") from exc
    if not isinstance(value, dict):
        raise CacClientError("CAC_RESPONSE_INVALID", "Mission response was not a JSON object.")
    return value
