"""REIN-C07 E: Stephanie workflow dispatch.

Stephanie records the objective and workflow identity, then invokes the owning
systems through their supported command surfaces. It does not reimplement Next,
Improve, Writer or Mission logic, and it never approves or applies a change.

Every outbound call is retained with its argv, return code, output hash and a
receipt id. A retained evidence file is not treated as proof of dispatch.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

NEXT_PY = Path(r"C:\Projects\next\venv\Scripts\python.exe")
if not NEXT_PY.exists():
    NEXT_PY = Path(r"C:\Users\ernan\AppData\Local\Programs\Python\Python313\python.exe")
NEXT_SCRIPT = Path(r"C:\Projects\next\scripts\c07_assess_book.py")
IMPROVE = Path(r"C:\Projects\improve\.venv\Scripts\improve.exe")
IMPROVE_CONFIG = Path(r"C:\Projects\improve\improve.yaml")
WRITER_PY = Path(r"C:\Projects\writer\venv\Scripts\python.exe")
WRITER_HANDOFF = Path(r"C:\Projects\writer\scripts\c07_build_handoff.py")
WRITER_ADMIT = Path(r"C:\Projects\writer\scripts\c07_admit.py")
MISSION_OUTCOMES = Path(r"C:\Projects\mission\backend\mission_control\rein_data\workflow_outcomes")


class DispatchError(RuntimeError):
    pass


def sha_bytes(data: bytes) -> str:
    return "sha256:" + hashlib.sha256(data).hexdigest()


def sha_file(path: Path) -> str:
    return sha_bytes(path.read_bytes())


def parse_json_output(text: str) -> dict[str, Any]:
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end <= start:
        raise DispatchError("command produced no JSON object")
    return json.loads(text[start:end + 1])


class StephanieDispatcher:
    def __init__(self, *, state_dir: Path | str, evidence_dir: Path | str,
                 mission_outcomes: Path | str = MISSION_OUTCOMES):
        self.state_dir = Path(state_dir)
        self.evidence_dir = Path(evidence_dir)
        self.mission_outcomes = Path(mission_outcomes)
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.evidence_dir.mkdir(parents=True, exist_ok=True)
        self.mission_outcomes.mkdir(parents=True, exist_ok=True)

    def _run(self, argv: list[str], *, cwd: Path, label: str,
             output_path: Path | None = None, write_stdout: bool = True) -> dict[str, Any]:
        started = datetime.now(timezone.utc).isoformat()
        result = subprocess.run(argv, cwd=str(cwd), capture_output=True, text=True,
                                encoding="utf-8", errors="replace")
        ended = datetime.now(timezone.utc).isoformat()
        if output_path is not None and write_stdout:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(result.stdout, encoding="utf-8")
        receipt = {
            "label": label,
            "argv": argv,
            "started_at": started,
            "ended_at": ended,
            "returncode": result.returncode,
            "stdout_tail": result.stdout[-4000:],
            "stderr_tail": result.stderr[-4000:],
            "output_path": str(output_path) if output_path else None,
            "output_sha256": sha_file(output_path) if output_path and output_path.exists() else None,
        }
        receipt["receipt_id"] = "dispatch-" + sha_bytes(
            json.dumps(receipt, sort_keys=True, separators=(",", ":")).encode("utf-8")
        )[:32]
        return receipt

    def dispatch_w1(self, request: dict[str, Any]) -> dict[str, Any]:
        workflow_id = request["workflow_id"]
        if not workflow_id.startswith("W1-"):
            raise DispatchError("workflow_id must name a W1 workflow")
        work = self.state_dir / workflow_id
        work.mkdir(parents=True, exist_ok=True)
        states = ["INTENT_RECORDED"]
        receipts: list[dict[str, Any]] = []
        stages: list[dict[str, Any]] = []

        # 1. Next assessment.
        states.append("DISPATCH_REQUESTED:next")
        next_out = work / "next-assessment.json"
        next_cmd = [
            str(NEXT_PY), str(NEXT_SCRIPT),
            "--paper-json", request["paper_json"],
            "--book-id", request["book_id"],
            "--book-title", request["book_title"],
            "--chapter-id", request["chapter_id"],
            "--chapter-title", request["chapter_title"],
            "--chapter-path", request["chapter_path"],
            "--section-start", request["section_start"],
            "--section-end", request["section_end"],
            "--revision", request["revision"],
            "--store", str(self.evidence_dir / "next-c07-store.db"),
            "--out", str(next_out),
        ]
        receipt = self._run(next_cmd, cwd=Path(r"C:\Projects\next"), label="next.assess",
                            output_path=next_out, write_stdout=False)
        receipts.append(receipt)
        if receipt["returncode"] != 0:
            states.append("EXECUTION_FAILED:next")
            return self._finish(workflow_id, request, states, receipts, stages, next_out=None,
                                improve_out=None, handoff_out=None, receipt_out=None,
                                final="FAILED", blocker="Next assessment failed")
        states.append("DISPATCH_ACCEPTED:next")
        next_e = json.loads(next_out.read_text(encoding="utf-8"))
        stages.append({"system": "next", "state": "completed",
                       "evidence": next_e["assessment"]["assessment_id"],
                       "detail": {"relationship": next_e["assessment"]["relationship"],
                                  "disposition": next_e["assessment"]["disposition"]}})
        states.append("EXECUTION_COMPLETED:next")

        # 2. Improve source + impact.
        source_id = request.get("source_id")
        if not source_id:
            states.append("DISPATCH_REQUESTED:improve.source")
            source_out = work / "improve-source.json"
            receipt = self._run([
                str(IMPROVE), "source", "add", "--file", request["source_file"],
                "--type", "paper", "--title", request["paper_title"],
                "--config", str(IMPROVE_CONFIG), "--json",
            ], cwd=Path(r"C:\Projects\improve"), label="improve.source", output_path=source_out)
            receipts.append(receipt)
            if receipt["returncode"] != 0:
                states.append("EXECUTION_FAILED:improve.source")
                return self._finish(workflow_id, request, states, receipts, stages, next_out,
                                    None, None, None, "FAILED", "Improve source registration failed")
            source_id = json.loads(source_out.read_text(encoding="utf-8"))["source_id"]
            states.append("DISPATCH_ACCEPTED:improve.source")

        states.append("DISPATCH_REQUESTED:improve.impact")
        improve_out = work / "improve-impact.json"
        receipt = self._run([
            str(IMPROVE), "impact", "analyse", source_id, "--book", request["book_id"],
            "--retrieval", "pgvector", "--config", str(IMPROVE_CONFIG), "--json",
        ], cwd=Path(r"C:\Projects\improve"), label="improve.impact", output_path=improve_out)
        receipts.append(receipt)
        if receipt["returncode"] != 0:
            states.append("EXECUTION_FAILED:improve.impact")
            return self._finish(workflow_id, request, states, receipts, stages, next_out,
                                None, None, None, "FAILED", "Improve impact analysis failed")
        states.append("DISPATCH_ACCEPTED:improve.impact")
        try:
            report = parse_json_output(improve_out.read_text(encoding="utf-8"))
        except DispatchError as exc:
            states.append("EXECUTION_FAILED:improve.parse")
            return self._finish(workflow_id, request, states, receipts, stages, next_out,
                                None, None, None, "FAILED", str(exc))
        improve_out.write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
        stages.append({"system": "improve", "state": "completed",
                       "evidence": report["report_id"],
                       "detail": {"summary": report.get("summary"),
                                  "cost_usd": 0.0}})
        states.append("EXECUTION_COMPLETED:improve")

        # 3. Writer handoff + admission, only if an actionable target exists.
        handoff_out = receipt_out = None
        final = "APPROVAL_PENDING"
        blocker = "Pending author approval; no production application."
        if request.get("candidate"):
            candidate = json.loads(Path(request["candidate"]).read_text(encoding="utf-8"))
            target_path = f"content/books/{candidate['book_id']}/{Path(candidate['chapter']).name}"
            matching = [a for a in report.get("assessments") or []
                        if (a.get("target") or {}).get("source_path") == target_path
                        and str(a.get("impact_level")).upper() in {"HIGH", "MEDIUM"}]
            if not matching:
                final = "NO_CHANGE"
                blocker = f"No actionable Improve assessment for {target_path}; correct abstention retained."
                states.append("EXECUTION_COMPLETED:improve.no_change")
            else:
                states.append("DISPATCH_REQUESTED:writer.handoff")
                handoff_out = work / "handoff.json"
                receipt = self._run([
                    str(WRITER_PY), str(WRITER_HANDOFF),
                    "--report", str(improve_out),
                    "--paper-json", request["paper_json"],
                    "--next-assessment", str(next_out),
                    "--candidate", request["candidate"],
                    "--out", str(handoff_out),
                ], cwd=Path(r"C:\Projects\writer"), label="writer.handoff", output_path=None)
                receipts.append(receipt)
                if receipt["returncode"] != 0:
                    states.append("EXECUTION_FAILED:writer.handoff")
                    final, blocker = "BLOCKED", "Writer handoff construction failed"
                else:
                    states.append("DISPATCH_ACCEPTED:writer.handoff")
                    states.append("DISPATCH_REQUESTED:writer.admit")
                    receipt_out = work / "writer-receipt.json"
                    receipt = self._run([
                        str(WRITER_PY), str(WRITER_ADMIT),
                        "--handoff", str(handoff_out), "--candidate", request["candidate"],
                        "--out", str(receipt_out),
                    ], cwd=Path(r"C:\Projects\writer"), label="writer.admit", output_path=None)
                    receipts.append(receipt)
                    if receipt["returncode"] != 0:
                        states.append("EXECUTION_FAILED:writer.admit")
                        final, blocker = "BLOCKED", "Writer admission failed"
                    else:
                        states.append("DISPATCH_ACCEPTED:writer.admit")
                        stages.append({"system": "writer", "state": "completed",
                                       "evidence": json.loads(receipt_out.read_text(encoding="utf-8"))["receipt_id"],
                                       "detail": {"approval": "NOT_DECIDED_BY_WRITER"}})
                        states.append("EXECUTION_COMPLETED:writer")
                        states.append("APPROVAL_PENDING")

        return self._finish(workflow_id, request, states, receipts, stages, next_out,
                            improve_out, handoff_out, receipt_out, final, blocker)

    def _finish(self, workflow_id: str, request: dict[str, Any], states: list[str],
                receipts: list[dict[str, Any]], stages: list[dict[str, Any]],
                next_out: Path | None, improve_out: Path | None,
                handoff_out: Path | None, receipt_out: Path | None,
                final: str, blocker: str) -> dict[str, Any]:
        outcome = {
            "contract": "mission.workflow-outcome.v1",
            "workflow_id": workflow_id,
            "objective": request["objective"],
            "research": {
                "paper_json": request["paper_json"],
                "title": request["paper_title"],
            },
            "target": {
                "book_id": request["book_id"],
                "chapter_id": request["chapter_id"],
                "chapter_path": request["chapter_path"],
                "revision": request["revision"],
            },
            "stages": stages,
            "state_transitions": states,
            "approval_state": "pending" if final == "APPROVAL_PENDING" else "not_required",
            "final_disposition": final,
            "blocker": blocker,
            "execution_cost_usd": 0.0,
            "evidence_refs": [str(p) for p in (next_out, improve_out, handoff_out, receipt_out) if p],
            "observed_at": datetime.now(timezone.utc).isoformat(),
        }
        dispatch = {
            "contract": "stephanie.dispatch-record.v1",
            "workflow_id": workflow_id,
            "outcome": outcome,
            "receipts": receipts,
            "outbound_requests": len(receipts),
            "all_returncodes_zero": all(r["returncode"] == 0 for r in receipts),
        }
        (self.state_dir / f"{workflow_id}-dispatch.json").write_text(
            json.dumps(dispatch, indent=1, ensure_ascii=False), encoding="utf-8"
        )
        (self.mission_outcomes / f"{workflow_id}.json").write_text(
            json.dumps(outcome, indent=1, ensure_ascii=False), encoding="utf-8"
        )
        return dispatch
