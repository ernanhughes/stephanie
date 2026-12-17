"""Unit tests for the Worker model bridge.

The governed path (``submit_governed`` / ``WorkerModelProvider``) is covered
first: it must send no physical model id, let Worker choose the model, pass the
caller's data policy, and surface Worker's failure code instead of falling back.

The legacy local-selection helpers are still covered as legacy so unrelated
callers keep working while they are migrated.

All HTTP is a stub transport: no network, no Worker required. A live smoke
check lives in ``scripts/worker_free_model_check.py``.
"""

from __future__ import annotations

import asyncio

import pytest

from stephanie.models.exceptions import ProviderInvocationError
from stephanie.models.request import ModelRequest
from stephanie.services.worker_model_bridge import (
    DEFAULT_DATA_POLICY,
    DEFAULT_GOVERNED_POLICY,
    FreeRoute,
    WorkerModelBlocked,
    WorkerModelBridge,
    WorkerModelProvider,
    WorkerModelResult,
    WorkerRequestRejected,
    WorkerUnavailable,
    _extract_output_text,
    _probe_succeeded,
    prefer_free_route,
)


class _Resp:
    def __init__(self, payload, status=200):
        self._payload = payload
        self.status_code = status

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def json(self):
        return self._payload


class _StubSession:
    def __init__(
        self,
        *,
        discovered=None,
        probe_results=None,
        get_error=None,
        work_results=None,
        work_error=None,
        work_status=200,
    ):
        self._discovered = discovered or []
        self._probe_results = probe_results or {}
        self._get_error = get_error
        self._work_results = list(work_results or [])
        self._work_error = work_error
        self._work_status = work_status
        self.get_calls: list[tuple[str, dict | None]] = []
        self.probe_calls: list[str] = []
        self.work_calls: list[dict] = []

    def get(self, url, params=None, timeout=None):
        self.get_calls.append((url, params))
        if self._get_error:
            raise self._get_error
        return _Resp({"schema_version": "worker.cli-models.v1", "models": self._discovered})

    def post(self, url, json=None, timeout=None):
        if str(url).endswith("/v1/work"):
            self.work_calls.append(json)
            if self._work_error:
                raise self._work_error
            payload = self._work_results.pop(0) if self._work_results else {}
            return _Resp(payload, status=self._work_status)
        model = (json or {}).get("model")
        self.probe_calls.append(model)
        return _Resp(self._probe_results.get(model, {"results": []}))


def _free_row(model_id: str) -> dict:
    provider, _, model = model_id.partition("/")
    return {
        "id": model_id,
        "provider": provider,
        "model": model,
        "free": True,
        "price_usd_per_million": 0,
    }


def _probe_ok(route_id: str) -> dict:
    return {
        "results": [
            {
                "model": route_id,
                "observation": {"status": "OK"},
                "provider_state": {"request_admissible": "ALLOWED"},
            }
        ]
    }


def _probe_blocked(route_id: str) -> dict:
    return {
        "results": [
            {
                "model": route_id,
                "observation": {"status": "FAILED", "failure": {"http_status": 503}},
                "provider_state": {"request_admissible": "BLOCKED", "status": "UNAVAILABLE"},
            }
        ]
    }


def _work_success(
    *,
    text: str = "governed answer",
    policy: str = "default",
    requested_route: str = "free-pool:opencode-go/subq-savant-1.4-free",
    observed_id: str = "opencode-go/subq-savant-1.4-free",
    observed_provider: str = "pi",
    observed_model: str = "subq-savant-1.4-free",
    cost: dict | None = None,
    usage: dict | None = None,
    execution_state: str = "MODEL_OUTPUT_OBSERVED",
) -> dict:
    model_execution = {
        "execution_id": "exec-test-1",
        "status": "SUCCEEDED",
        "requested": {
            "route": requested_route,
            "provider": "pi",
            "model": observed_id,
            "policy": policy,
        },
        "observed": {
            "id": observed_id,
            "provider": observed_provider,
            "model": observed_model,
            "family": "unknown",
            "family_source": "unknown",
            "mapping_version": "v1",
            "matches_request": True,
        },
        "cost": cost
        or {"economic_tier": "free", "status": "free", "amount": 0, "amount_known": True},
        "usage": usage or {"input_tokens": 77, "output_tokens": 11, "total_tokens": 88},
        "latency_ms": 1234,
        "attempts": [{"transport": "pi-rpc", "status": "SUCCEEDED"}],
        "fallback_path": [requested_route],
        "execution_state": execution_state,
    }
    return {
        "schema": "worker.work-result.v1",
        "request_id": "wrq_test",
        "work_id": "work_test",
        "status": "AWAITING_ACCEPTANCE",
        "output": text,
        "model_execution": model_execution,
        "execution": {"backend": "model"},
    }


def _work_blocked(
    code: str = "free_pool_insufficient",
    message: str = "verified free pool has 0 model(s)",
    state: str = "NOT_STARTED_POLICY_BLOCKED",
) -> dict:
    return {
        "schema": "worker.work-result.v1",
        "request_id": "wrq_blocked",
        "status": "BLOCKED",
        "unresolved": [{"code": code, "message": message}],
        "model_execution": {
            "execution_id": "exec-blocked",
            "status": "BLOCKED",
            "error": {"type": code, "message": message},
            "execution_state": state,
            "attempts": [],
            "fallback_path": [],
            "latency_ms": 3,
            "requested": {"route": "", "provider": "", "model": "", "policy": "default"},
        },
        "execution": {"backend": "model"},
    }


# ---------------------------------------------------------------------------
# governed path: no model id, policy, data policy
# ---------------------------------------------------------------------------


def test_governed_submission_sends_no_model_id_and_defaults():
    session = _StubSession(work_results=[_work_success()])
    bridge = WorkerModelBridge(session=session)

    bridge.submit_governed("hello governed")

    assert len(session.work_calls) == 1
    body = session.work_calls[0]
    assert body["execution"] == {"backend": "model", "policy": DEFAULT_GOVERNED_POLICY}
    assert "model" not in body["execution"]
    assert body["parameters"]["data_policy"] == DEFAULT_DATA_POLICY == "private"
    # No discovery/probing happens on the governed path.
    assert session.get_calls == []
    assert session.probe_calls == []


def test_governed_submission_honours_configured_policy_and_data_policy():
    session = _StubSession(work_results=[_work_success(policy="subscription.default")])
    bridge = WorkerModelBridge(session=session)

    bridge.submit_governed("hello", policy="subscription.default", data_policy="local_only")

    body = session.work_calls[0]
    assert body["execution"] == {"backend": "model", "policy": "subscription.default"}
    assert body["parameters"]["data_policy"] == "local_only"


def test_governed_submission_rejects_unknown_data_policy_before_http():
    session = _StubSession(work_results=[_work_success()])
    bridge = WorkerModelBridge(session=session)

    with pytest.raises(ValueError, match="unsupported Worker data policy"):
        bridge.submit_governed("hello", data_policy="public")

    assert session.work_calls == []


# ---------------------------------------------------------------------------
# governed path: observed result
# ---------------------------------------------------------------------------


def test_governed_submission_parses_observed_identity_cost_and_usage():
    session = _StubSession(
        work_results=[
            _work_success(
                text="observed text",
                policy="default",
                cost={
                    "economic_tier": "free",
                    "status": "free",
                    "amount": 0,
                    "amount_known": True,
                },
                usage={"input_tokens": 77, "output_tokens": 11, "total_tokens": 88},
            )
        ]
    )
    bridge = WorkerModelBridge(session=session)

    result = bridge.submit_governed("hello")

    assert isinstance(result, WorkerModelResult)
    assert result.text == "observed text"
    assert result.status == "SUCCEEDED"
    assert result.policy == "default"
    assert result.requested_route == "free-pool:opencode-go/subq-savant-1.4-free"
    assert result.observed_id == "opencode-go/subq-savant-1.4-free"
    assert result.observed_model == "subq-savant-1.4-free"
    assert result.observed_provider == "pi"
    assert result.matches_request is True
    assert result.economic_tier == "free"
    assert result.cost_status == "free"
    assert result.cost_amount == 0
    assert result.cost_amount_known is True
    assert (result.input_tokens, result.output_tokens, result.total_tokens) == (77, 11, 88)
    assert result.usage["total_tokens"] == 88
    assert result.execution_state == "MODEL_OUTPUT_OBSERVED"
    assert result.fallback_path == ("free-pool:opencode-go/subq-savant-1.4-free",)
    assert result.request_id == "wrq_test"
    assert result.work_id == "work_test"
    # Metadata carries the same evidence and never the prompt.
    metadata = result.as_metadata()
    assert metadata["observed_provider"] == "pi"
    assert "hello" not in str(metadata)


# ---------------------------------------------------------------------------
# governed path: controlled failures
# ---------------------------------------------------------------------------


def test_governed_submission_surfaces_blocked_with_worker_failure_code():
    session = _StubSession(work_results=[_work_blocked()])
    bridge = WorkerModelBridge(session=session)

    with pytest.raises(WorkerModelBlocked) as excinfo:
        bridge.submit_governed("hello")

    error = excinfo.value
    assert error.code == "free_pool_insufficient"
    assert "free_pool_insufficient" in str(error)
    assert error.evidence["execution_state"] == "NOT_STARTED_POLICY_BLOCKED"
    # It is a provider error, so a provider caller sees a controlled failure.
    assert isinstance(error, ProviderInvocationError)


def test_governed_submission_surfaces_data_policy_block():
    session = _StubSession(
        work_results=[
            _work_blocked(
                code="data_policy_violation",
                message="route data policy is incompatible",
                state="NOT_STARTED_POLICY_BLOCKED",
            )
        ]
    )
    bridge = WorkerModelBridge(session=session)

    with pytest.raises(WorkerModelBlocked) as excinfo:
        bridge.submit_governed("private content")

    assert excinfo.value.code == "data_policy_violation"


def test_governed_submission_rejects_http_error_with_worker_code():
    session = _StubSession(
        work_results=[{"error": {"code": "INVALID_REQUEST", "message": "execution.policy must be a plain policy id"}}],
        work_status=400,
    )
    bridge = WorkerModelBridge(session=session)

    with pytest.raises(WorkerRequestRejected) as excinfo:
        bridge.submit_governed("hello")

    assert excinfo.value.code == "INVALID_REQUEST"
    assert excinfo.value.evidence["http_status"] == 400


def test_governed_submission_reports_unreachable_worker():
    session = _StubSession(work_error=ConnectionError("worker down"))
    bridge = WorkerModelBridge(session=session)

    with pytest.raises(WorkerUnavailable) as excinfo:
        bridge.submit_governed("hello")

    assert excinfo.value.code == "worker_unavailable"
    assert "worker down" in str(excinfo.value)


# ---------------------------------------------------------------------------
# governed provider
# ---------------------------------------------------------------------------


def test_worker_model_provider_uses_governed_path_and_records_identity():
    session = _StubSession(work_results=[_work_success()])
    provider = WorkerModelProvider(WorkerModelBridge(session=session))

    response = asyncio.run(
        provider.invoke(ModelRequest(model="worker/governed", prompt="hello provider"))
    )

    assert len(session.work_calls) == 1
    assert "model" not in session.work_calls[0]["execution"]
    assert session.get_calls == []
    assert response.output_text == "governed answer"
    assert response.model_id == "opencode-go/subq-savant-1.4-free"
    assert response.provider == "pi"
    assert response.metadata["worker_governed"] is True
    assert response.metadata["observed_provider"] == "pi"
    assert response.metadata["policy"] == "default"
    assert response.usage.input_tokens == 77
    assert response.usage.output_tokens == 11
    assert response.usage.total_tokens == 88


def test_worker_model_provider_surfaces_blocked_as_provider_error():
    session = _StubSession(work_results=[_work_blocked()])
    provider = WorkerModelProvider(WorkerModelBridge(session=session))

    with pytest.raises(ProviderInvocationError) as excinfo:
        asyncio.run(provider.invoke(ModelRequest(model="worker/governed", prompt="hello")))

    assert isinstance(excinfo.value, WorkerModelBlocked)
    assert excinfo.value.code == "free_pool_insufficient"
    assert excinfo.value.provider == "worker"


# ---------------------------------------------------------------------------
# legacy local selection (kept for compatibility)
# ---------------------------------------------------------------------------


def test_free_route_parses_cli_row_and_defaults_to_training_allowed():
    route = FreeRoute.from_cli_row(_free_row("opencode/space-bunny-free"))
    assert route.id == "opencode/space-bunny-free"
    assert route.provider == "opencode"
    assert route.model == "space-bunny-free"
    assert route.price_usd_per_million == 0.0
    assert route.is_training_allowed


def test_probe_succeeded_requires_ok_and_not_blocked():
    assert _probe_succeeded(_probe_ok("a/b")) is True
    assert _probe_succeeded(_probe_blocked("a/b")) is False
    assert _probe_succeeded({"results": []}) is False
    assert _probe_succeeded({}) is False
    # OK status but explicitly blocked must not count as success.
    assert _probe_succeeded(
        {"results": [{"observation": {"status": "OK"}, "provider_state": {"request_admissible": "BLOCKED"}}]}
    ) is False


def test_select_free_route_returns_none_and_negative_caches_when_all_blocked():
    session = _StubSession(
        discovered=[_free_row("opencode/space-bunny-free"), _free_row("opencode/mimo-v2.6-flash-free")],
        probe_results={
            "opencode/space-bunny-free": _probe_blocked("opencode/space-bunny-free"),
            "opencode/mimo-v2.6-flash-free": _probe_blocked("opencode/mimo-v2.6-flash-free"),
        },
    )
    bridge = WorkerModelBridge(session=session)

    assert bridge.select_free_route() is None
    assert session.probe_calls == ["opencode/space-bunny-free", "opencode/mimo-v2.6-flash-free"]
    # Negative cache: no further probes within the TTL.
    assert bridge.select_free_route() is None
    assert len(session.probe_calls) == 2


def test_select_free_route_picks_the_first_admissible_route():
    session = _StubSession(
        discovered=[_free_row("opencode/space-bunny-free"), _free_row("opencode/mimo-v2.6-flash-free")],
        probe_results={
            "opencode/space-bunny-free": _probe_blocked("opencode/space-bunny-free"),
            "opencode/mimo-v2.6-flash-free": _probe_ok("opencode/mimo-v2.6-flash-free"),
        },
    )
    bridge = WorkerModelBridge(session=session)

    route = bridge.select_free_route()
    assert route is not None and route.id == "opencode/mimo-v2.6-flash-free"
    # Cached: a second call returns it without probing again.
    assert bridge.select_free_route().id == "opencode/mimo-v2.6-flash-free"
    assert len(session.probe_calls) == 2


def test_select_free_route_is_silent_when_worker_is_unreachable():
    bridge = WorkerModelBridge(session=_StubSession(get_error=ConnectionError("worker down")))
    assert bridge.select_free_route() is None
    assert "worker down" in bridge.status()["last_error"]


def test_discover_paid_routes_filters_provider_and_price_and_sorts():
    rows = [
        {"id": "opencode-go/gpt-6-luna", "provider": "opencode-go", "free": False, "price_usd_per_million": 0.75},
        {"id": "opencode-go/muse-spark-1.3-contributor", "provider": "opencode-go", "free": False, "price_usd_per_million": 0.2},
        {"id": "opencode-go/muse-spark-1.2-contributor", "provider": "opencode-go", "free": False, "price_usd_per_million": 0.2},
        {"id": "opencode/space-bunny-free", "provider": "opencode", "free": True, "price_usd_per_million": 0},
        {"id": "opencode/deepseek-v4-flash", "provider": "opencode", "free": False, "price_usd_per_million": 0.28},
    ]
    session = _StubSession(discovered=rows)
    bridge = WorkerModelBridge(session=session)

    paid = bridge.discover_paid_routes()
    # only opencode-go, non-free, <= 0.40/M, cheapest first
    assert [r.id for r in paid] == [
        "opencode-go/muse-spark-1.2-contributor",
        "opencode-go/muse-spark-1.3-contributor",
    ]
    assert all(r.provider == "opencode-go" and not r.is_free for r in paid)


def test_select_route_prefers_free_then_falls_back_to_cheapest_paid():
    rows = [
        {"id": "opencode-go/muse-spark-1.3-contributor", "provider": "opencode-go", "free": False, "price_usd_per_million": 0.2},
        {"id": "opencode/space-bunny-free", "provider": "opencode", "free": True, "price_usd_per_million": 0},
    ]
    # Free is admissible -> use it.
    session = _StubSession(
        discovered=rows,
        probe_results={"opencode/space-bunny-free": _probe_ok("opencode/space-bunny-free")},
    )
    route = WorkerModelBridge(session=session).select_route()
    assert route is not None and route.is_free and route.id == "opencode/space-bunny-free"

    # Free is blocked -> use the cheapest opencode-go route within the cap.
    session2 = _StubSession(
        discovered=[r for r in rows if r["free"] is True],
        probe_results={"opencode/space-bunny-free": _probe_blocked("opencode/space-bunny-free")},
    )
    session2._discovered = rows  # paid rows also visible to discovery
    route2 = WorkerModelBridge(session=session2).select_route(allow_paid=True)
    assert route2 is not None and not route2.is_free
    assert route2.id == "opencode-go/muse-spark-1.3-contributor"
    assert route2.price_usd_per_million == 0.2


def test_select_route_flags_control_free_and_paid_tiers():
    free_blocked = _probe_blocked("opencode/space-bunny-free")
    rows = [
        {"id": "opencode/space-bunny-free", "provider": "opencode", "free": True, "price_usd_per_million": 0},
        {"id": "opencode-go/muse-spark-1.3-contributor", "provider": "opencode-go", "free": False, "price_usd_per_million": 0.2},
        {"id": "opencode-go/gpt-6-luna", "provider": "opencode-go", "free": False, "price_usd_per_million": 0.75},
    ]

    def _bridge():
        return WorkerModelBridge(
            session=_StubSession(
                discovered=rows,
                probe_results={"opencode/space-bunny-free": free_blocked},
            )
        )

    # Paid disabled -> free only -> None (must fall back to Ollama).
    assert _bridge().select_route(allow_free=True, allow_paid=False) is None

    # Paid enabled -> cheapest opencode-go within the cap.
    chosen = _bridge().select_route(allow_free=True, allow_paid=True, max_price_usd_per_million=0.40)
    assert chosen is not None and chosen.id == "opencode-go/muse-spark-1.3-contributor"
    assert chosen.price_usd_per_million == 0.2

    # Cap excludes everything -> None.
    assert _bridge().select_route(allow_free=False, allow_paid=True, max_price_usd_per_million=0.1) is None


def test_select_route_honours_a_preferred_model_outside_the_cap():
    rows = [
        {"id": "opencode-go/muse-spark-1.3-contributor", "provider": "opencode-go", "free": False, "price_usd_per_million": 0.2},
        {"id": "opencode-go/deepseek-v4.1-flash", "provider": "opencode-go", "free": False, "price_usd_per_million": 0.6},
    ]
    # Preferred paid route is used even though it exceeds the 0.40 cap...
    chosen = WorkerModelBridge(session=_StubSession(discovered=rows)).select_route(
        allow_paid=True, max_price_usd_per_million=0.40,
        preferred_model="opencode-go/deepseek-v4.1-flash",
    )
    assert chosen is not None and chosen.id == "opencode-go/deepseek-v4.1-flash"

    # ...but is skipped when paid routes are not allowed.
    assert WorkerModelBridge(session=_StubSession(discovered=rows)).select_route(
        allow_paid=False, preferred_model="opencode-go/deepseek-v4.1-flash"
    ) is None

    # An unknown preference falls back to automatic selection.
    auto = WorkerModelBridge(session=_StubSession(discovered=rows)).select_route(
        allow_paid=True, preferred_model="opencode-go/does-not-exist"
    )
    assert auto is not None and auto.id == "opencode-go/muse-spark-1.3-contributor"


def test_select_route_returns_none_when_nothing_is_within_the_cap():
    rows = [
        {"id": "opencode-go/gpt-6-luna", "provider": "opencode-go", "free": False, "price_usd_per_million": 0.75},
    ]
    from stephanie.services.worker_model_bridge import DEFAULT_MAX_PRICE_USD_PER_MILLION

    assert DEFAULT_MAX_PRICE_USD_PER_MILLION == 0.40  # hard cap default
    bridge = WorkerModelBridge(session=_StubSession(discovered=rows))
    assert bridge.select_route() is None


def test_legacy_submit_prompt_still_names_the_selected_route():
    session = _StubSession(work_results=[{"output_text": "legacy answer"}])
    bridge = WorkerModelBridge(session=session)
    route = FreeRoute.from_cli_row(_free_row("opencode/space-bunny-free"))

    assert bridge.submit_prompt("hello", route=route) == "legacy answer"
    body = session.work_calls[0]
    # Legacy behaviour is preserved deliberately: the route is named locally.
    assert body["execution"] == {"model": "opencode/space-bunny-free"}


def test_prefer_free_route_never_raises_when_worker_is_absent():
    bridge = WorkerModelBridge(session=_StubSession(get_error=ConnectionError("no worker")))
    assert prefer_free_route(bridge=bridge) is None


def test_extract_output_text_handles_common_result_shapes():
    assert _extract_output_text({"output_text": "hello"}) == "hello"
    assert _extract_output_text({"result": {"output": "nested"}}) == "nested"
    assert _extract_output_text({"attempts": [{"output_text": "attempt"}]}) == "attempt"
    assert _extract_output_text({"unrelated": 1}) == ""
    assert _extract_output_text({}) == ""
