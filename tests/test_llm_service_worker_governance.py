"""LLMService + governed Worker routing (WORKER-ROUTING-03).

When ``model_defaults.enabled`` is set, Stephanie must not select a model
locally and must not silently continue on Ollama when Worker blocks or fails.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from stephanie.services import llm_service as llm_service_module
from stephanie.services.llm_service import LLMService
from stephanie.services.worker_model_bridge import (
    WorkerModelBlocked,
    WorkerModelResult,
)


class _Logger:
    def __init__(self):
        self.events: list[tuple[str, dict]] = []

    def log(self, event, payload=None):
        self.events.append((event, payload or {}))


class _FakeBridge:
    def __init__(self, *, result=None, error=None):
        self._result = result
        self._error = error
        self.calls: list[tuple[str, dict]] = []

    def submit_governed(self, prompt, **kwargs):
        self.calls.append((prompt, kwargs))
        if self._error is not None:
            raise self._error
        return self._result


def _service(**model_defaults) -> LLMService:
    return LLMService(
        cfg={"model_defaults": model_defaults},
        memory=SimpleNamespace(),
        container=SimpleNamespace(),
        logger=_Logger(),
    )


def _result(**overrides) -> WorkerModelResult:
    values = dict(
        text="governed answer",
        status="SUCCEEDED",
        policy="default",
        requested_route="free-pool:opencode-go/subq-savant-1.4-free",
        observed_id="opencode-go/subq-savant-1.4-free",
        observed_model="subq-savant-1.4-free",
        observed_provider="pi",
        economic_tier="free",
        cost_status="free",
        cost_amount=0.0,
        cost_amount_known=True,
        input_tokens=7,
        output_tokens=3,
        total_tokens=10,
    )
    values.update(overrides)
    return WorkerModelResult(**values)


def test_complete_surfaces_worker_blocked_without_ollama_fallback(monkeypatch):
    litellm_calls: list[dict] = []
    monkeypatch.setattr(
        llm_service_module.litellm,
        "completion",
        lambda **kwargs: litellm_calls.append(kwargs),
    )
    service = _service(enabled=True, policy="default", data_policy="private")
    service._worker_bridge = _FakeBridge(
        error=WorkerModelBlocked("free_pool_insufficient", "no verified free model")
    )

    with pytest.raises(WorkerModelBlocked) as excinfo:
        service.complete("hello", context={}, agent_cfg={}, agent_name="test")

    assert excinfo.value.code == "free_pool_insufficient"
    assert litellm_calls == []


def test_complete_uses_governed_path_and_returns_observed_identity():
    service = _service(enabled=True, policy="default", data_policy="private")
    bridge = _FakeBridge(result=_result())
    service._worker_bridge = bridge

    out = service.complete("hello", context={}, agent_cfg={}, agent_name="test")

    assert out["text"] == "governed answer"
    assert out["model_name"] == "opencode-go/subq-savant-1.4-free"
    assert out["worker"]["observed_provider"] == "pi"
    assert out["worker"]["policy"] == "default"
    prompt, kwargs = bridge.calls[0]
    assert prompt == "hello"
    assert kwargs["policy"] == "default"
    assert kwargs["data_policy"] == "private"


def test_complete_data_policy_defaults_private_and_caller_can_override():
    default_service = _service(enabled=True)
    default_bridge = _FakeBridge(result=_result())
    default_service._worker_bridge = default_bridge
    default_service.complete("hello", context={}, agent_cfg={}, agent_name="test")
    assert default_bridge.calls[0][1]["data_policy"] == "private"

    override_service = _service(enabled=True)
    override_bridge = _FakeBridge(result=_result())
    override_service._worker_bridge = override_bridge
    override_service.complete(
        "hello",
        context={"worker_data_policy": "local_only"},
        agent_cfg={},
        agent_name="test",
    )
    assert override_bridge.calls[0][1]["data_policy"] == "local_only"


def test_complete_without_worker_routing_keeps_the_normal_provider(monkeypatch):
    litellm_calls: list[dict] = []

    def completion(**kwargs):
        litellm_calls.append(kwargs)
        return {"choices": [{"message": {"content": "ollama answer"}}]}

    monkeypatch.setattr(llm_service_module.litellm, "completion", completion)
    service = _service(enabled=False)
    service._worker_bridge = _FakeBridge(error=AssertionError("must not be used"))

    out = service.complete("hello", context={}, agent_cfg={}, agent_name="test")

    assert out["text"] == "ollama answer"
    assert out["model_name"] == "ollama/qwen3"
    assert len(litellm_calls) == 1
