import pytest

from sis.services.worker_chat import WorkerChatError, WorkerChatService


def test_budget_snapshot_uses_configured_investigation_id(tmp_path):
    service = WorkerChatService(
        config={
            "model_route": "private-test",
            "investigation_id": "STEPHANIE-FIX-01",
            "budget_ledger_path": str(tmp_path / "budget.sqlite3"),
            "budget_ceiling_usd": 5.0,
        },
        tool_registry=None,
        client=object(),
    )

    snapshot = service.budget.snapshot()

    assert snapshot["investigation_id"] == "STEPHANIE-FIX-01"
    assert snapshot["ceiling_usd"] == 5.0
    assert snapshot["available_usd"] == 5.0


def test_budget_snapshot_separates_conversation_usage(tmp_path):
    service = WorkerChatService(
        config={
            "model_route": "private-test",
            "investigation_id": "STEPHANIE-FIX-01",
            "budget_ledger_path": str(tmp_path / "budget.sqlite3"),
            "budget_ceiling_usd": 5.0,
        },
        tool_registry=None,
        client=object(),
    )
    first = service.budget.reserve(
        investigation_id="STEPHANIE-FIX-01", conversation_id=11,
        turn_request_id="turn-a", call_index=1, amount_usd=0.02,
    )
    second = service.budget.reserve(
        investigation_id="STEPHANIE-FIX-01", conversation_id=12,
        turn_request_id="turn-b", call_index=1, amount_usd=0.02,
    )
    service.budget.reconcile(first, worker_request_id="wrq-a", low_usd=0.003, high_usd=0.004)
    service.budget.reconcile(second, worker_request_id="wrq-b", low_usd=0.004, high_usd=0.005)

    snapshot = service.budget.snapshot(conversation_id=11)

    assert snapshot["conversation_committed_and_reserved_high_usd"] == 0.004
    assert snapshot["committed_and_reserved_high_usd"] == 0.009


def test_conversation_budget_blocks_next_reservation_and_isolated_from_other_chats(tmp_path):
    service = WorkerChatService(
        config={
            "model_route": "private-test",
            "investigation_id": "STEPHANIE-FIX-01",
            "budget_ledger_path": str(tmp_path / "budget.sqlite3"),
            "budget_ceiling_usd": 5.0,
        },
        tool_registry=None,
        client=object(),
    )
    first = service.budget.reserve(
        investigation_id="STEPHANIE-FIX-01", conversation_id=21,
        turn_request_id="turn-a", call_index=1, amount_usd=0.02,
        conversation_ceiling_usd=0.02,
    )
    service.budget.reconcile(first, worker_request_id="wrq-a", low_usd=0.001, high_usd=0.001)

    with pytest.raises(WorkerChatError) as error:
        service.budget.reserve(
            investigation_id="STEPHANIE-FIX-01", conversation_id=21,
            turn_request_id="turn-b", call_index=1, amount_usd=0.02,
            conversation_ceiling_usd=0.02,
        )

    assert error.value.code == "CONVERSATION_BUDGET_EXHAUSTED"
    other_chat = service.budget.reserve(
        investigation_id="STEPHANIE-FIX-01", conversation_id=22,
        turn_request_id="turn-c", call_index=1, amount_usd=0.02,
        conversation_ceiling_usd=0.02,
    )
    assert other_chat
