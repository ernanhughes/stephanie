"""REIN-C07 G: W2 capability-proposal contract tests."""
from __future__ import annotations

import pytest

from stephanie.services.w2_capability import (
    W2ProposalError,
    build_proposal,
    validate_proposal,
)


def proposal():
    return build_proposal(
        workflow_id="W2-C07-real-001",
        research={"canonical_id": "arxiv:2611.35707v1", "title": "TIMA"},
        capability="experience-driven reusable memory",
        profiles={"current": "research-assistant subset", "target": "persistent personal AI", "ecosystem": "AI memory exists"},
        classification="integration_gap",
        determination={"what": "experience internalization"},
        smallest_falsifiable_experiment={"task_count": 20},
        expected_compute={"cost_usd": 0.0, "local": True},
        independent_verification={"required": True, "status": "blocked"},
        potential_benefit={"measure": "reuse success"},
        evidence_paths=[],
    )


def test_proposal_is_pending_and_not_executed():
    record = proposal()
    assert record["contract"] == "stephanie.w2-capability-proposal.v1"
    assert record["status"] == "pending_author_approval"
    assert record["executed"] is False
    assert record["self_modification"] is False
    assert record["implementation_authorised"] is False


def test_proposal_rejects_execution_or_self_modification():
    with pytest.raises(W2ProposalError):
        validate_proposal({**proposal(), "executed": True})
    with pytest.raises(W2ProposalError):
        validate_proposal({**proposal(), "self_modification": True})


def test_proposal_rejects_missing_fields_and_bad_classification():
    broken = proposal()
    broken.pop("determination")
    with pytest.raises(W2ProposalError):
        validate_proposal(broken)
    with pytest.raises(W2ProposalError):
        validate_proposal({**proposal(), "classification": "invented"})


def test_independent_verification_is_required():
    with pytest.raises(W2ProposalError):
        validate_proposal({**proposal(), "independent_verification": {"required": False}})
