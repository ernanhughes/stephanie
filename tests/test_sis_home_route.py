from types import SimpleNamespace

from fastapi import FastAPI
from fastapi.testclient import TestClient
import pytest
from pydantic import ValidationError

from sis.routes.chats import ConversationCreateRequest, ConversationPreferencesRequest, _chat_readiness
from sis.routes.pipelines import router


def test_home_redirects_to_conversations():
    app = FastAPI()
    app.include_router(router)

    response = TestClient(app).get("/", follow_redirects=False)

    assert response.status_code == 303
    assert response.headers["location"] == "/chats"


def test_worker_profile_is_reported_as_worker_only():
    state = SimpleNamespace(
        cfg={"chat_runtime": {
            "enabled": True,
            "readiness": {"live_persistence_verified": True},
            "worker_chat": {"enabled": True, "model_route": "default_luna_go"},
            "model": {"name": None, "api_base": None},
            "routing": {"routes": []},
        }},
        auth_settings=SimpleNamespace(ready=True, disabled=True),
        database_ready=True,
    )
    request = SimpleNamespace(app=SimpleNamespace(state=state))

    readiness = _chat_readiness(request)

    assert readiness["enabled"] is True
    assert readiness["worker_enabled"] is True
    assert readiness["model_name"] == "worker/default_luna_go"


def test_conversation_budget_limit_is_optional_and_bounded():
    assert ConversationCreateRequest(title="No separate cap").conversation_budget_ceiling_usd is None
    configured = ConversationPreferencesRequest(conversation_budget_ceiling_usd=0.25)
    assert configured.conversation_budget_ceiling_usd == 0.25
    assert "conversation_budget_ceiling_usd" in configured.model_fields_set

    with pytest.raises(ValidationError):
        ConversationCreateRequest(conversation_budget_ceiling_usd=0.01)
    with pytest.raises(ValidationError):
        ConversationPreferencesRequest(conversation_budget_ceiling_usd=5.01)
