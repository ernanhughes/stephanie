"""REIN-C07 G: first W2 capability-proposal contract.

Stephanie consumes real research evidence and the three capability profiles.
The proposal is pending only: it does not implement, modify or self-approve a
capability.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

CONTRACT = "stephanie.w2-capability-proposal.v1"
REQUIRED = (
    "contract", "workflow_id", "research", "capability", "profiles",
    "classification", "determination", "smallest_falsifiable_experiment",
    "expected_compute", "independent_verification", "potential_benefit",
    "status", "executed", "self_modification",
)


class W2ProposalError(ValueError):
    pass


def _sha(path: Path) -> str:
    return "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()


def evidence_ref(path: Path) -> dict[str, str]:
    return {"path": str(path), "sha256": _sha(path)}


def validate_proposal(proposal: dict[str, Any]) -> dict[str, Any]:
    missing = [key for key in REQUIRED if key not in proposal]
    if missing:
        raise W2ProposalError(f"missing fields: {', '.join(missing)}")
    if proposal["contract"] != CONTRACT:
        raise W2ProposalError("unsupported W2 contract")
    if proposal["status"] != "pending_author_approval":
        raise W2ProposalError("a W2 proposal must remain pending author approval")
    if proposal["executed"] is not False or proposal["self_modification"] is not False:
        raise W2ProposalError("W2 must not execute or self-modify")
    if proposal["classification"] not in {
        "capability_gap", "integration_gap", "optimisation_opportunity", "duplication_risk"
    }:
        raise W2ProposalError("unsupported classification")
    if not proposal["independent_verification"].get("required"):
        raise W2ProposalError("independent verification must be required")
    return proposal


def build_proposal(
    *,
    workflow_id: str,
    research: dict[str, Any],
    capability: str,
    profiles: dict[str, Any],
    classification: str,
    determination: dict[str, Any],
    smallest_falsifiable_experiment: dict[str, Any],
    expected_compute: dict[str, Any],
    independent_verification: dict[str, Any],
    potential_benefit: dict[str, Any],
    evidence_paths: list[Path],
) -> dict[str, Any]:
    proposal = {
        "contract": CONTRACT,
        "workflow_id": workflow_id,
        "research": research,
        "capability": capability,
        "profiles": profiles,
        "classification": classification,
        "determination": determination,
        "smallest_falsifiable_experiment": smallest_falsifiable_experiment,
        "expected_compute": expected_compute,
        "independent_verification": independent_verification,
        "potential_benefit": potential_benefit,
        "status": "pending_author_approval",
        "executed": False,
        "self_modification": False,
        "implementation_authorised": False,
        "evidence": [evidence_ref(path) for path in evidence_paths],
        "limitations": [
            "Single arXiv preprint; abstract-level evidence; not independently replicated.",
            "The proposal is pending; no Stephanie capability was implemented or modified.",
            "Independent verification is required before any implementation decision.",
        ],
    }
    return validate_proposal(proposal)
