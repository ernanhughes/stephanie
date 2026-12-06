# sis/main.py
from __future__ import annotations

from contextlib import asynccontextmanager
from datetime import datetime
import os
import re
from fastapi import FastAPI, Request
from fastapi.staticfiles import StaticFiles
from sis.template_utils import SISTemplates
from stephanie.core.logging.json_logger import JSONLogger
from stephanie.memory.memory_tool import MemoryTool
from sis.routes import arena, db, nexus, pipelines, models, logs, plan_traces, documents, mars, learning
from sis.routes import casebooks as casebooks_routes
from sis.routes import chats, cards, mission_tools
from sis.routes import explore_ui
from sis.routes import overnight_ui
from sis.routes import ssp
from sis.utils.date_utls import short_dt, datetimeformat
from stephanie.services.service_container import ServiceContainer
from stephanie.services.registry_loader import load_services_profile
from sis.routes import codecheck as codecheck_routes
from sis.routes import auth as auth_routes
from sis.routes import health as health_routes
from sis.routes import writer as writer_routes
from sis.routes import stephanie as stephanie_routes
from sis.security import SISAuthMiddleware, SessionStore, load_auth_settings
from sis.services.chat_execution import ConversationExecutionService
from sis.services.worker_execution import WorkerExecutionService
from stephanie.services.execution_experience import ExecutionExperienceService
from stephanie.services.stn06_experiment import Stn06ExperimentService
from stephanie.services.tool_registry_service import ToolRegistryService
from stephanie.tools.mission_books import configure_mission_context
from stephanie.tools import cac_ecosystem_tool as _cac_tools
from stephanie.tools.cac_ecosystem_tool import configure_cac_context
from sis.services.worker_chat import WorkerChatService
from psycopg2 import OperationalError as PostgresOperationalError

from hydra import initialize, compose
from dotenv import load_dotenv
from omegaconf import OmegaConf

def load_sis_cfg(overrides: list[str] | None = None):
    config_name = os.environ.get("SIS_CONFIG_NAME", "sis")
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", config_name):
        raise ValueError("SIS_CONFIG_NAME must be a simple Hydra config name")
    with initialize(version_base=None, config_path="../config"):  # path containing sis.yaml
        cfg = compose(config_name=config_name, overrides=overrides or [])
    return cfg

@asynccontextmanager
async def lifespan(application: FastAPI):
    try:
        yield
    finally:
        try:
            await application.state.container.shutdown()
        finally:
            application.state.memory.close()


app = FastAPI(
    title="Stephanie Insight System (SIS)",
    lifespan=lifespan,
    docs_url=None,
    redoc_url=None,
    openapi_url=None,
)

# Load a repo-root .env before composing config so STEPHANIE_DB_* (and other)
# overrides written there take effect. Real environment variables win: values
# already exported are not overwritten. Docker images exclude .env, so this is a
# no-op in the container.
load_dotenv()

app.state.cfg = load_sis_cfg()
app.state.logger = JSONLogger("logs/sis.jsonl")
app.state.auth_settings = load_auth_settings()
app.state.auth_sessions = SessionStore(app.state.auth_settings)
try:
    app.state.memory = MemoryTool(cfg=app.state.cfg, logger=app.state.logger)
except PostgresOperationalError as exc:
    db = app.state.cfg.get("db", {}) or {}
    raise RuntimeError(
        "Could not connect to PostgreSQL for user "
        f"{db.get('user')!r} at {db.get('host')}:{db.get('port')} "
        f"(database {db.get('name')!r}).\n"
        "Set the password via the environment or a repo-root .env file:\n"
        '  $env:STEPHANIE_DB_PASSWORD = "<password>"   # PowerShell this session\n'
        "  STEPHANIE_DB_PASSWORD=<password>            # repo-root .env file\n"
        "Other overrides: STEPHANIE_DB_HOST, STEPHANIE_DB_PORT, "
        "STEPHANIE_DB_USER, STEPHANIE_DB_NAME."
    ) from exc
app.state.database_ready = bool(app.state.memory.database_identity()["matches"])
app.state.identity = health_routes.capture_identity(app)
app.state.container = ServiceContainer(
    cfg=app.state.cfg, memory=app.state.memory, logger=app.state.logger
)
app.state.chat_execution = ConversationExecutionService(
    memory=app.state.memory,
    container=app.state.container,
    cfg=app.state.cfg,
    logger=app.state.logger,
)
mission_context_cfg = OmegaConf.to_container(app.state.cfg.get("mission_context", {}), resolve=True)
configure_mission_context(mission_context_cfg if isinstance(mission_context_cfg, dict) else {})
configure_cac_context(mission_context_cfg if isinstance(mission_context_cfg, dict) else {})
app.state.tool_registry = ToolRegistryService(packages=[], service_facts={
    "mission": {"is_healthy": bool((mission_context_cfg or {}).get("enabled", False)), "status": "healthy" if (mission_context_cfg or {}).get("enabled", False) else "unavailable"}
})
app.state.tool_registry.initialize()
worker_chat_cfg = OmegaConf.to_container(
    (app.state.cfg.get("chat_runtime", {}) or {}).get("worker_chat", {}), resolve=True
)
app.state.worker_chat = WorkerChatService(
    config=worker_chat_cfg if isinstance(worker_chat_cfg, dict) else {},
    tool_registry=app.state.tool_registry,
)
app.state.chat_execution.worker_chat = app.state.worker_chat

# Optional Writer runtime discovery. Read-only; execution stays gated.
def _build_writer_bridge():
    from omegaconf import OmegaConf
    from stephanie.integrations.writer_runtime import (
        WriterRuntimeBridge,
        WriterRuntimeConfig,
    )

    raw = app.state.cfg.get("writer") if hasattr(app.state.cfg, "get") else None
    if raw is None:
        app.state.writer_cfg = {}
        return None
    cfg = OmegaConf.to_container(raw, resolve=True) if not isinstance(raw, dict) else raw
    app.state.writer_cfg = cfg
    if not cfg.get("enabled", False):
        return None
    return WriterRuntimeBridge(
        WriterRuntimeConfig(
            project_root=cfg.get("project_root"),
            writer_executable=cfg.get("writer_executable"),
            timeout_seconds=int(cfg.get("timeout_seconds", 30)),
            enable_execution=bool(cfg.get("enable_execution", False)),
        )
    )


app.state.writer_bridge = _build_writer_bridge()
app.add_middleware(SISAuthMiddleware)

# Put into app.state so routers can access without importing main
app.state.templates = SISTemplates(directory="sis/templates")
app.state.templates.env.globals["now"] = datetime.now
app.state.templates.env.filters["short_dt"] = short_dt
# after you set up templates
app.state.templates.env.filters["datetimeformat"] = datetimeformat

load_services_profile(
    cfg=app.state.cfg,
    memory=app.state.memory,
    container=app.state.container,
    logger=app.state.logger,
    profile_path="config/services/default.yaml",
    supervisor=None,
)

app.state.container.register(
    "sis_worker_execution",
    lambda: WorkerExecutionService(
        memory=app.state.memory,
        cfg=app.state.cfg,
        logger=app.state.logger,
    ),
)
app.state.worker_execution = app.state.container.get("sis_worker_execution")
app.state.container.register(
    "sis_execution_experience",
    lambda: ExecutionExperienceService(
        memory=app.state.memory,
        cfg=app.state.cfg,
        logger=app.state.logger,
    ),
)
app.state.execution_experience = app.state.container.get("sis_execution_experience")
app.state.container.register(
    "sis_stn06_experiment",
    lambda: Stn06ExperimentService(
        memory=app.state.memory,
        cfg=app.state.cfg,
        logger=app.state.logger,
        experience_service=app.state.execution_experience,
    ),
)
app.state.stn06_experiment = app.state.container.get("sis_stn06_experiment")


app.mount("/static", StaticFiles(directory="sis/static"), name="static")

# Add custom headers for JS modules
@app.middleware("http")
async def add_js_module_headers(request: Request, call_next):
    response = await call_next(request)
    
    # Add module header for JS files
    if request.url.path.endswith(".js"):
        response.headers["Content-Type"] = "application/javascript"
        
    return response

# Include routers
app.include_router(auth_routes.router)
app.include_router(health_routes.router)
app.include_router(pipelines.router)
app.include_router(models.router)
app.include_router(db.router)
app.include_router(logs.router)
app.include_router(plan_traces.router)
app.include_router(documents.router)
app.include_router(mars.router)
app.include_router(casebooks_routes.router)
app.include_router(chats.router)
app.include_router(mission_tools.router)
app.include_router(arena.router)
app.include_router(cards.router)
app.include_router(learning.router)
app.include_router(explore_ui.router)
app.include_router(overnight_ui.router)
app.include_router(nexus.router)
app.include_router(codecheck_routes.router)
app.include_router(writer_routes.router)
app.include_router(stephanie_routes.router)

# # After app = FastAPI(...)
# class SISContainer:
#     """Minimal DI bridge so GAP Risk can discover services already in SIS.
#     Add attributes here as your stack grows (metrics_service, tiny, hrm, event bus, etc.).
#     """
#     def __init__(self, app):
#         self.app = app
#         # Preferred unified scorer if present (contract: score_text_pair)
#         self.metrics_service = app.state.container.get_or_none("scoring")

#         # Tiny & HRM monitors (any attribute name you use; best-effort discovery)
#         self.tiny_scorer = (
#             getattr(app.state, "tiny_scorer", None)
#             or getattr(app.state, "monitor_tiny", None)
#             or getattr(app.state, "tiny", None)
#         )
#         self.hrm_scorer = getattr(app.state, "hrm_scorer", None) or getattr(app.state, "hrm", None)

#         # Optional event publisher for arena/overlay; method: publish(topic, payload)
#         self.event_publisher = getattr(app.state, "event_publisher", None)

# Mount JSON API under /v1/gap/risk
# app.include_router(create_gap_risk_router(app.state.container), prefix="/v1/gap/risk", tags=["gap-risk"])

# Mount SIS UI for risk
# Yeah app.include_router(risk_ui.router)

# try:
#     from stephanie.components.ssp.component import SSPComponent
#     from stephanie.utils.trace_logger import attach_to_app
#     app.state.ssp = SSPComponent(app.state.cfg.components.ssp, app.state.memory, app.state.container, app.state.logger)
#     attach_to_app(app, jsonl_path="logs/plan_traces.jsonl", enable_stdout=False)
# except Exception as e:
#     # Don't crash SIS if SSP isn't ready; you can still turn it on later
#     app.state.ssp = None
#     logger.info({"msg": "SSP not initialized at boot", "error": str(e)})
app.include_router(ssp.router, prefix="/ssp")   # ← add prefix
