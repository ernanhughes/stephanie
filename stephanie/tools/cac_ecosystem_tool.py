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
        "state": "summary_only",
        "narrowing_hint": hint,
        "note": "The full catalogue projection exceeded the conversational bound; request one application or a narrower query.",
    })
    return minimal


def _summary_item(item: dict[str, Any]) -> dict[str, Any]:
    # Keep list rows small enough that the current 36-application catalogue is
    # returned complete. Detail tools carry kind, capability counts and errors.
    row = {
        "app_id": _text(item.get("app_id"), 120),
        "name": _text(item.get("name"), 120),
        "readiness": _text(item.get("readiness"), 40) or "unknown",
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
            "unknown_readiness_count": sum(
                1 for item in raw_items if str(item.get("readiness") or "unknown") == "unknown"),
            "duplicate_app_ids": raw.get("duplicate_app_ids", []),
            "note": "Declared participation and independent qualification are separate. Readiness 'unknown' means the catalogue has no current healthy observation, not that the application is broken. An absent stale/qualified flag means false.",
            "unknowns": ["Manifest readiness is unknown unless infrastructure, functional and operational observations are fresh and healthy."],
        }
        if len(items) > len(returned):
            result["truncated"] = True
            result["narrowing_hint"] = "Filter by q/category/stale or call cac_application_detail for one app_id."
        result = _bounded(result, identity=["source", "retrieved_at", "total_matching", "returned"],
                          hint="Filter by q/category/stale or request one application.")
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
            "coverage_definition": _text(raw.get("note"), 400),
            "unknowns": ["Coverage only measures readable CAC manifests; it does not measure quality, health or independent qualification."],
            "note": _READ_NOTE,
        }
    except CacClientError as exc:
        return exc.as_result()


@tool(ToolSpec(
    name="cac_application_detail", version="1.0.0",
    summary="Read one CAC application's declaration, observations, qualification, capabilities, problems and declared dependencies. Separates declared facts from observations and missing evidence.",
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
        observation = representations.get("observation") if isinstance(representations.get("observation"), dict) else {}
        summary = raw.get("summary") if isinstance(raw.get("summary"), dict) else {}
        dims = observation.get("dimensions") if isinstance(observation.get("dimensions"), dict) else {}
        dimensions = {name: _dimension_view(dims.get(name)) for name in
                      ("infrastructure", "functional", "operational", "quality", "purpose")}
        apps = declaration.get("application") if isinstance(declaration.get("application"), dict) else {}
        capabilities = declaration.get("capabilities") if isinstance(declaration.get("capabilities"), list) else []
        views = raw.get("views") if isinstance(raw.get("views"), dict) else {}
        problems = views.get("problems") if isinstance(views.get("problems"), list) else []
        dependencies = views.get("dependencies") if isinstance(views.get("dependencies"), list) else []
        source = observation.get("source") if isinstance(observation.get("source"), dict) else {}
        missing = [f"{name} observation is {dimensions[name]['status']}"
                   for name in dimensions if dimensions[name]["status"] == "unknown"]
        if dimensions and any(dimensions[name]["stale"] for name in dimensions):
            missing.append("One or more declared observations are stale and were downgraded to unknown.")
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
            "qualification": qualification,
            "readiness": _text(observation.get("readiness"), 40) or "unknown",
            "any_stale": bool(observation.get("any_stale")),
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
            "authority_note": _AUTHORITY_NOTE,
            "note": _READ_NOTE,
        }
        return _bounded(result, identity=["source", "retrieved_at", "app_id", "name", "readiness",
                                          "any_stale", "qualification", "missing_evidence"],
                        hint="Request cac_capabilities, cac_dependencies or cac_blockers for one app_id.")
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
    summary="Read Mission's current loopback health observations and keep them separate from stale manifest declarations. Missing or non-loopback surfaces stay unknown.",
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
            if observed_key is None and declared_key is None:
                raise CacClientError("CAC_APP_NOT_FOUND",
                                     "The requested application is not present in Mission CAC observations.")
            result = {
                "source": "Mission CAC observations",
                "observed_at": _text(raw.get("observed_at"), 80),
                "retrieved_at": _utc_now(),
                "app_id": observed_key or declared_key or app_id,
                "live_observation": observed,
                "declaration": declared,
                "freshness": "live_probe" if observed and observed.get("status") != "unknown"
                             else "unknown_or_unobserved",
                "note": "A live observation is not the same as a manifest declaration. If no loopback health surface is registered, the live state remains unknown.",
                "unknowns": [] if observed else ["No live observation surface is registered for this application."],
            }
        else:
            readiness_counts: dict[str, int] = {}
            for row in declared_all.values():
                key = str(row.get("readiness") or "unknown")
                readiness_counts[key] = readiness_counts.get(key, 0) + 1
            result = {
                "source": "Mission CAC observations",
                "observed_at": _text(raw.get("observed_at"), 80),
                "retrieved_at": _utc_now(),
                "observed": observed_all,
                # A catalogue-wide declaration map is too large for a model
                # continuation. Return counts plus only the exceptions; the
                # per-app branch retains the full declaration.
                "declared": {
                    "count": len(declared_all),
                    "readiness_counts": readiness_counts,
                    "stale_app_ids": [key for key, row in declared_all.items() if row.get("any_stale")][:40],
                    "non_unknown": [
                        {"app_id": key, **{field: row[field] for field in ("readiness", "any_stale")
                                           if field in row}}
                        for key, row in declared_all.items() if row.get("readiness") != "unknown"
                    ][:20],
                },
                "note": "Observed values are on-demand loopback probes. Declared values are manifest claims; an expired declaration is stale, not current.",
                "unknowns": [
                    "Only explicitly registered loopback surfaces are probed; all other live states are unknown.",
                    "A declared healthy readiness is not a live observation.",
                ],
            }
        return _bounded(result, identity=["source", "observed_at", "retrieved_at", "app_id",
                                          "live_observation", "declaration", "freshness", "note"],
                        hint="Request one app_id for a focused observation.")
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
            result["interpretation"] = "This kind reads declared observation readiness. It does not probe live services; use cac_observations for current loopback health."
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
]
