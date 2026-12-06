# sis/routes/health.py
"""Health / status routes.

* ``GET /healthz`` -- JSON, machine-readable. ``sis/security.py`` already treats
  ``/healthz`` as public, so this works for probes without a session.
* ``GET /health``  -- JSON alias; the local probes were already calling this.
* ``GET /status``  -- the human-readable page linked from the nav.

Every probe is defensive: a failing check degrades that row, it never turns the
endpoint into a 500.
"""

from __future__ import annotations

import datetime
import logging
import os
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse

logger = logging.getLogger(__name__)

router = APIRouter()

#: Checks that make the whole service unhealthy when they fail. Everything else
#: is informational (e.g. an intentionally disabled service is not a fault).
CRITICAL_CHECKS = {"database", "database_ready"}


def _safe(fn: Callable[[], Any], default: Any = None) -> Any:
    try:
        return fn()
    except Exception as exc:  # noqa: BLE001 - health must never 500
        logger.warning("health probe failed: %s", exc, exc_info=True)
        return default


def _check(
    name: str,
    ok: bool,
    detail: str,
    data: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    return {
        "name": name,
        "status": "ok" if ok else "degraded",
        "critical": name in CRITICAL_CHECKS,
        "detail": detail,
        "data": data or {},
    }


def _cfg_section(cfg: Any, name: str) -> Dict[str, Any]:
    try:
        section = cfg.get(name, {}) if hasattr(cfg, "get") else {}
        return dict(section or {})
    except Exception:  # noqa: BLE001
        return {}


# ---------------------------------------------------------------- identity


STEPHANIE_IDENTITY_SCOPE = (
    "sis",
    "stephanie",
    "config",
    "tests",
    "requirements.txt",
    "requirements_sis.txt",
    "requirements_docker.txt",
    "pyproject.toml",
    "setup.py",
    "cac_adapter.py",
    "cultivation-app.json",
)


def _load_identity_core() -> tuple[Any, str, Dict[str, Any]]:
    """Load the canonical dependency-free identity engine.

    Stephanie's venv does not install the Cultivation package.  The live
    ecosystem keeps it at ``CAC_SDK_PATH`` (default C:\\Projects\\cultivation\\
    src); loading it is read-only and identified explicitly in the runtime
    block.  Failure is explicit and never fabricates a fingerprint.
    """
    try:
        import cultivation.identity as core  # type: ignore

        return core, "installed_package", {"state": "available"}
    except Exception:
        pass
    configured = os.environ.get("CAC_SDK_PATH", "").strip()
    candidates = [Path(configured).expanduser()] if configured else []
    candidates.append(Path(r"C:\Projects\cultivation\src"))
    for candidate in candidates:
        if (candidate / "cultivation" / "identity.py").is_file():
            if str(candidate) not in sys.path:
                sys.path.insert(0, str(candidate))
            try:
                import cultivation.identity as core  # type: ignore

                return core, str(candidate), {
                    "state": "available",
                    "loaded_from_sibling_checkout": True,
                    "source": str(candidate),
                }
            except Exception as exc:  # noqa: BLE001
                return None, str(candidate), {
                    "state": "failed",
                    "error": f"{type(exc).__name__}: {exc}"[:300],
                }
    return None, "", {"state": "unavailable", "error": "Cultivation identity engine not found"}


def capture_identity(app: Any) -> Dict[str, Any]:
    """Capture runtime identity once, before the service starts serving."""
    root = Path(__file__).resolve().parents[2]
    core, engine_source, engine_state = _load_identity_core()
    if core is None:
        return {
            "schema": "cac-runtime-identity-v1",
            "state": "failed",
            "app_id": "stephanie",
            "app_version": _stephanie_version(),
            "repository": str(root),
            "source_fingerprint": None,
            "source_revision": None,
            "qualification_identity": {
                "state": "unknown",
                "independent_level": None,
                "reason": "No independent qualification record is stored.",
            },
            "captured_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "identity_engine": engine_state,
            "limitations": [
                "Runtime identity could not be captured; no source fingerprint is claimed.",
                engine_state.get("error", "identity engine unavailable"),
            ],
        }
    sdk: Dict[str, Any] = {"name": "cultivation-cac", "state": "unknown"}
    try:
        from cultivation.contract import CAC_VERSION, SDK_VERSION  # type: ignore

        sdk = {
            "name": "cultivation-cac",
            "version": SDK_VERSION,
            "contract_version": CAC_VERSION,
            "state": "available",
            "engine_source": engine_source,
        }
    except Exception:
        sdk["engine_source"] = engine_source
    config_paths = [
        "pyproject.toml",
        "setup.py",
        "requirements.txt",
        "requirements_sis.txt",
        "config/sis.yaml",
        "cac_adapter.py",
        "cultivation-app.json",
    ]
    try:
        deps = core.dependency_identity(root)
    except Exception as exc:  # noqa: BLE001
        deps = {"kind": "dependencies", "state": "failed", "fingerprint": None, "error": type(exc).__name__}
    try:
        config = core.config_identity(root, config_paths)
    except Exception as exc:  # noqa: BLE001
        config = {"kind": "configuration", "state": "failed", "fingerprint": None, "error": type(exc).__name__}
    identity = core.capture_runtime_identity(
        "stephanie",
        kind="service",
        component="backend",
        app_version=_stephanie_version(),
        source_path=root,
        source_scope=list(STEPHANIE_IDENTITY_SCOPE),
        repository=str(root),
        build=core.build_identity(
            "backend",
            kind="source-runtime",
            metadata={"note": "Stephanie runs from its checkout; there is no separate backend artifact."},
        ),
        config=config,
        dependencies=deps,
        sdk=sdk,
        entrypoint=str(Path(__file__).resolve()),
        module_files=[
            Path(__file__).resolve(),
            Path(__file__).resolve().parents[1] / "main.py",
        ],
        extra_limitations=[
            "Stephanie runtime identity is process evidence, not independent qualification.",
            "The CAC qualification/adoption files are owned by a separate commission; identity capture is read-only.",
            f"Identity engine source: {engine_source or 'not found'}.",
        ],
    )
    identity["identity_engine"] = engine_state
    identity["implementation_scope"] = list(STEPHANIE_IDENTITY_SCOPE)
    identity["service"] = {
        "name": getattr(app, "title", "Stephanie Insight System (SIS)"),
        "instance": getattr(app.state, "database_ready", None),
    }
    return identity


def _stephanie_version() -> str:
    try:
        import stephanie  # type: ignore

        return str(getattr(stephanie, "__version__", "unknown"))
    except Exception:
        return "unknown"


def _collect(request: Request) -> Dict[str, Any]:
    state = request.app.state
    checks: List[Dict[str, Any]] = []

    # --- database identity (the thing that was silently pointing at `co`) ----
    identity = _safe(lambda: state.memory.database_identity(), {}) or {}
    if not isinstance(identity, dict):
        identity = {"raw": str(identity)}
    matches = bool(identity.get("matches"))
    checks.append(
        _check(
            "database",
            matches,
            "connected database matches the configured one"
            if matches
            else "connected database does NOT match the configured one",
            identity,
        )
    )

    ready = bool(getattr(state, "database_ready", False))
    checks.append(
        _check(
            "database_ready",
            ready,
            f"boot identity check passed={ready}",
        )
    )

    # --- store counts ------------------------------------------------------
    counts: Dict[str, int] = {}
    for label in ("pipeline_runs", "papers", "casebooks", "cases", "documents"):
        store = getattr(state.memory, label, None)
        if store is None or not hasattr(store, "count"):
            continue
        value = _safe(lambda s=store: int(s.count()))
        if value is not None:
            counts[label] = value
    checks.append(
        _check("stores", bool(counts), f"{len(counts)} stores counted", counts)
    )

    # --- newest pipeline run (did anything actually run?) -------------------
    newest: Dict[str, Any] = {}
    rows = _safe(lambda: state.memory.pipeline_runs.list(limit=1), []) or []
    if rows:
        row = rows[0]
        newest = {
            "id": getattr(row, "id", None),
            "name": getattr(row, "name", None),
            "created_at": str(getattr(row, "created_at", "") or ""),
        }
    checks.append(
        _check(
            "pipeline_runs",
            bool(newest),
            f"newest run: {newest.get('id')} ({newest.get('created_at')})"
            if newest
            else "no pipeline runs recorded",
            newest,
        )
    )

    # --- Writer bridge -----------------------------------------------------
    bridge = getattr(state, "writer_bridge", None)
    wstatus = _safe(lambda: bridge.status(), {}) if bridge is not None else {}
    if not isinstance(wstatus, dict):
        wstatus = {}
    writer_ok = bool(wstatus.get("writer_executable"))
    checks.append(
        _check(
            "writer",
            writer_ok,
            "Writer CLI resolved" if writer_ok else "Writer CLI not found",
            wstatus,
        )
    )

    # --- optional services (informational) ---------------------------------
    cfg = getattr(state, "cfg", None)
    services = {}
    for name in ("worker", "chat_runtime", "experience_learning", "stn06_experiment", "writer"):
        section = _cfg_section(cfg, name)
        if section:
            services[name] = bool(section.get("enabled", False))
    checks.append(
        _check(
            "services",
            True,
            ", ".join(f"{k}={'on' if v else 'off'}" for k, v in sorted(services.items()))
            or "no optional services configured",
            services,
        )
    )

    critical_failures = [c["name"] for c in checks if c["critical"] and c["status"] != "ok"]
    if critical_failures:
        status = "unhealthy"
    elif any(c["status"] != "ok" for c in checks):
        status = "degraded"
    else:
        status = "healthy"

    return {
        "status": status,
        "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "critical_failures": critical_failures,
        "checks": checks,
        "identity": getattr(state, "identity", None),
    }


@router.get("/healthz")
def healthz(request: Request) -> Dict[str, Any]:
    """Machine-readable health (public -- see sis/security.py)."""
    return _collect(request)


@router.get("/health")
def health(request: Request) -> Dict[str, Any]:
    """Alias for /healthz."""
    return _collect(request)


@router.get("/status", response_class=HTMLResponse)
def status_page(request: Request):
    """Human-readable health page."""
    templates = request.app.state.templates
    payload = _collect(request)
    return templates.TemplateResponse(
        "health.html",
        {
            "request": request,
            "payload": payload,
            "checks": payload["checks"],
            "active_page": "status",
        },
    )
