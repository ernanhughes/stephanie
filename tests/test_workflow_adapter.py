"""REIN-C06 H: thin Stephanie W1 adapter qualification."""
from __future__ import annotations

from pathlib import Path

import pytest

from stephanie.services.workflow_adapter import (
    StephanieWorkflowAdapter,
    WorkflowAdapterError,
)

EVIDENCE = Path(r"C:\Projects\rein\evidence-local")


@pytest.fixture
def adapter(tmp_path):
    return StephanieWorkflowAdapter(state_dir=tmp_path / "state", evidence_dir=EVIDENCE)


def test_initiate_and_observe_real_w1(adapter):
    created = adapter.initiate_w1(
        objective="Investigate optical context compression for the Context book",
        research_id="arxiv:2611.30130v1",
        book_id="context",
        chapter_id="11-chapter",
    )
    assert created["contract"] == "stephanie.w1-workflow.v1"
    observed = adapter.observe_w1()
    assert observed["workflow_id"] == "W1-C06-real-001"
    assert observed["research_id"] == "arxiv:2611.30130v1"
    assert {stage["system"] for stage in observed["stages"]} >= {
        "next", "improve", "writer", "capsule", "workbench", "rein", "mission"
    }
    assert all(stage["state"] != "missing" for stage in observed["stages"])
    assert observed["final_disposition"] == "test_qualified"
    assert observed["execution_cost_usd"] == 0.0
    assert any("Test-only" in blocker for blocker in observed["blockers"])
    assert any("Independent semantic review" in blocker for blocker in observed["blockers"])


def test_explain_is_accurate_about_partial_completion(adapter):
    adapter.initiate_w1(
        objective="Investigate optical context compression for the Context book",
        research_id="arxiv:2611.30130v1",
        book_id="context",
        chapter_id="11-chapter",
    )
    text = adapter.explain_w1()
    assert "W1-C06-real-001" in text
    assert "test_qualified" in text
    assert "Test-only approval" in text
    assert "Independent semantic review" in text
    assert "$0.0" in text


def test_w2_contract_is_prepared_but_not_executed(adapter):
    contract = adapter.prepare_w2_contract(
        research_id="arxiv:2611.30130v1",
        capability="context-cost-aware routing",
        objective="Propose a Stephanie capability improvement without applying it",
    )
    assert contract["contract"] == "stephanie.w2-capability-proposal.v1"
    assert contract["status"] == "prepared_not_executed"
    assert contract["executed"] is False
    assert contract["self_modification"] is False
    assert any(stage["state"] == "proposal_only" for stage in contract["stages"])


def test_unknown_workflow_is_rejected(adapter):
    with pytest.raises(WorkflowAdapterError):
        adapter.observe_w1("W1-does-not-exist")


def test_bad_workflow_id_is_rejected(adapter):
    with pytest.raises(WorkflowAdapterError):
        adapter.initiate_w1(
            objective="x", research_id="r", book_id="b", chapter_id="c",
            workflow_id="../escape",
        )
