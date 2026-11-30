"""Thin Stephanie coordination adapter for supported W1 workflows.

Stephanie does not reimplement Next discovery, Improve assessment, Writer
proposal generation, Worker execution, or Workbench application. It retains
the user objective and workflow identity, delegates each stage to the owning
system, and observes the retained evidence.

This adapter is qualified against the REIN-C06 W1 evidence bundle. It does not
claim operational readiness beyond those retained records.
"""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

W1_CONTRACT = "stephanie.w1-workflow.v1"
W2_CONTRACT = "stephanie.w2-capability-proposal.v1"
_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,119}$")


class WorkflowAdapterError(ValueError):
    pass


@dataclass(frozen=True)
class WorkflowStage:
    system: str
    state: str
    evidence: str


@dataclass
class W1Workflow:
    contract: str
    workflow_id: str
    objective: str
    created_at: str
    research_id: str
    book_id: str
    chapter_id: str
    stages: list[WorkflowStage] = field(default_factory=list)
    blockers: list[str] = field(default_factory=list)
    approval_required: str = "author/operator approval before production application"
    approval_state: str = "pending"
    execution_cost_usd: float = 0.0
    final_disposition: str = "in_progress"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class StephanieWorkflowAdapter:
    """Initiate and observe W1 without duplicating owning-system logic."""

    def __init__(self, *, state_dir: Path | str, evidence_dir: Path | str):
        self.state_dir = Path(state_dir)
        self.evidence_dir = Path(evidence_dir)
        self.state_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # initiation
    # ------------------------------------------------------------------
    def initiate_w1(
        self,
        *,
        objective: str,
        research_id: str,
        book_id: str,
        chapter_id: str,
        workflow_id: str = "W1-C06-real-001",
    ) -> dict[str, Any]:
        if not objective.strip():
            raise WorkflowAdapterError("objective must be non-empty")
        if not _ID.fullmatch(workflow_id):
            raise WorkflowAdapterError("workflow_id must be an opaque identifier")
        record = W1Workflow(
            contract=W1_CONTRACT,
            workflow_id=workflow_id,
            objective=objective.strip(),
            created_at=datetime.now(timezone.utc).isoformat(),
            research_id=research_id,
            book_id=book_id,
            chapter_id=chapter_id,
            stages=[
                WorkflowStage("next", "delegated", "Next knowledge-delta assessment"),
                WorkflowStage("improve", "delegated", "Improve impact assessment"),
                WorkflowStage("writer", "delegated", "Writer candidate admission"),
                WorkflowStage("capsule", "delegated", "Capsule evidence continuity"),
                WorkflowStage("workbench", "delegated", "Workbench disposable apply/undo"),
                WorkflowStage("rein", "delegated", "REIN workflow integrity"),
                WorkflowStage("mission", "delegated", "Mission workflow record"),
            ],
            final_disposition="initiated",
        )
        path = self.state_dir / f"{workflow_id}.json"
        path.write_text(json.dumps(record.to_dict(), indent=1), encoding="utf-8")
        return record.to_dict()

    # ------------------------------------------------------------------
    # observation
    # ------------------------------------------------------------------
    def _read(self, name: str) -> dict[str, Any] | None:
        path = self.evidence_dir / name
        if not path.is_file():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return None

    def observe_w1(self, workflow_id: str = "W1-C06-real-001") -> dict[str, Any]:
        state_path = self.state_dir / f"{workflow_id}.json"
        if not state_path.is_file():
            raise WorkflowAdapterError(f"unknown workflow: {workflow_id}")
        state = json.loads(state_path.read_text(encoding="utf-8"))
        next_e = self._read("next-c06-assessment.json") or {}
        improve = self._read("improve-impact-c06-evidence.json") or {}
        receipt = self._read("writer-c06-candidate-receipt.json") or {}
        capsule = self._read("capsule-c06-continuity.json") or {}
        workbench = self._read("workbench-c06-w1-apply-undo.json") or {}
        rein = self._read("rein-c06-w1-integrity.json") or {}
        mission = self._read("rein_snapshot-refreshed-c06.json") or {}

        stages = [
            WorkflowStage(
                "next",
                "executed" if next_e.get("assessment") else "missing",
                f"{next_e.get('assessment', {}).get('assessment_id', '')} "
                f"{next_e.get('assessment', {}).get('relationship', '')} "
                f"{next_e.get('assessment', {}).get('disposition', '')}".strip(),
            ),
            WorkflowStage(
                "improve",
                "executed" if improve.get("report_id") else "missing",
                f"{improve.get('report_id', '')}; {improve.get('summary', {})}; "
                f"cost ${improve.get('usage', {}).get('cost_usd', 0)}",
            ),
            WorkflowStage(
                "writer",
                "executed" if receipt.get("receipt_id") else "missing",
                f"{receipt.get('receipt_id', '')}; "
                f"{receipt.get('assessment', {}).get('candidate_delta_gate', '')}; "
                f"eligibility {receipt.get('assessment', {}).get('application_eligibility', '')}",
            ),
            WorkflowStage(
                "capsule",
                "executed" if capsule.get("catalogue_ok") else "missing",
                f"{capsule.get('capsule_source', {}).get('capsule_id', '')}; "
                f"catalogue_ok={capsule.get('catalogue_ok')}",
            ),
            WorkflowStage(
                "workbench",
                "executed_test_only" if workbench.get("test_only") else "missing",
                f"{workbench.get('approval', {}).get('approval_id', '')}; "
                f"restore={workbench.get('undo', {}).get('byte_identical_restore')}",
            ),
            WorkflowStage(
                "rein",
                "executed_builder" if rein.get("verdict") else "missing",
                f"{rein.get('verdict', '')}; independent={rein.get('independent')}",
            ),
            WorkflowStage(
                "mission",
                "recorded" if mission.get("workflows") else "missing",
                "Mission snapshot contains the W1 workflow",
            ),
        ]

        blockers = []
        if workbench.get("test_only"):
            blockers.append("Test-only approval used; production approval has not been executed.")
        if not rein.get("independent"):
            blockers.append("Independent semantic review is unavailable.")
        if receipt.get("assessment", {}).get("application_eligibility") == "NOT_DECIDED_BY_WRITER":
            blockers.append("Writer does not decide application eligibility; Workbench/author authority remains required.")

        mission_w1 = next(
            (w for w in mission.get("workflows", []) if w.get("id") == "W1"), {}
        )
        observed = {
            **state,
            "stages": [asdict(stage) for stage in stages],
            "blockers": blockers,
            "approval_state": "test_only_used_production_pending"
            if workbench.get("test_only") else "pending",
            "execution_cost_usd": improve.get("usage", {}).get("cost_usd", 0.0),
            "final_disposition": mission_w1.get("status", "in_progress"),
            "mission_blocker": mission_w1.get("blocker", ""),
        }
        return observed

    def explain_w1(self, workflow_id: str = "W1-C06-real-001") -> str:
        observed = self.observe_w1(workflow_id)
        done = [s["system"] for s in observed["stages"] if s["state"] != "missing"]
        blocked = [s["system"] for s in observed["stages"] if s["state"] == "missing"]
        lines = [
            f"Workflow {observed['workflow_id']}: {observed['objective']}",
            f"Research {observed['research_id']} -> {observed['book_id']} / {observed['chapter_id']}.",
            f"Completed stages: {', '.join(done) if done else 'none'}.",
            f"Final disposition: {observed['final_disposition']}.",
            f"Execution cost: ${observed['execution_cost_usd']}.",
        ]
        if blocked:
            lines.append(f"Missing stages: {', '.join(blocked)}.")
        if observed["blockers"]:
            lines.append("Blockers: " + " ".join(observed["blockers"]))
        if observed["mission_blocker"]:
            lines.append("Mission blocker: " + observed["mission_blocker"])
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # W2 preparation (no execution, no self-modification)
    # ------------------------------------------------------------------
    def prepare_w2_contract(
        self,
        *,
        research_id: str,
        capability: str,
        objective: str,
        workflow_id: str = "W2-C06-prepared",
    ) -> dict[str, Any]:
        if not objective.strip() or not capability.strip():
            raise WorkflowAdapterError("objective and capability must be non-empty")
        contract = {
            "contract": W2_CONTRACT,
            "workflow_id": workflow_id,
            "research_id": research_id,
            "capability": capability,
            "objective": objective.strip(),
            "status": "prepared_not_executed",
            "executed": False,
            "self_modification": False,
            "approval_required": "author approval before any Stephanie capability change",
            "stages": [
                {"system": "next", "state": "delegated", "evidence": "research opportunity"},
                {"system": "improve", "state": "delegated", "evidence": "capability impact assessment"},
                {"system": "stephanie", "state": "proposal_only", "evidence": "capability proposal"},
                {"system": "workbench", "state": "not_invoked", "evidence": "approval/application gate"},
                {"system": "mission", "state": "not_invoked", "evidence": "visibility"},
            ],
            "limitations": [
                "This is a prepared contract; no W2 workflow was executed.",
                "No self-modification or capability application is authorised.",
            ],
        }
        path = self.state_dir / f"{workflow_id}.json"
        path.write_text(json.dumps(contract, indent=1), encoding="utf-8")
        return contract
