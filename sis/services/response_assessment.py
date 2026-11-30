"""Strict, non-executing parsing of returned Capsule response contracts."""
from __future__ import annotations

import hashlib
import json
import re
from typing import Any


def _digest(text: str) -> str:
    return "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()


def _metadata_sections(raw: str) -> tuple[str | None, str | None, str | None]:
    lines = raw.splitlines()
    metadata = next((i for i, line in enumerate(lines) if re.fullmatch(r"\s*metadata_yaml\s*:?\s*", line, re.I)), None)
    notes = next((i for i, line in enumerate(lines) if re.fullmatch(r"\s*change_notes\s*:?\s*", line, re.I)), None)
    if metadata is None or notes is None or notes <= metadata:
        return None, None, "Expected separate metadata_yaml and change_notes sections."
    candidate = lines[metadata + 1:notes]
    while candidate and not candidate[0].strip(): candidate.pop(0)
    while candidate and not candidate[-1].strip(): candidate.pop()
    if candidate and re.fullmatch(r"\s*```(?:yaml|yml)?\s*", candidate[0], re.I):
        candidate = candidate[1:]
    if candidate and re.fullmatch(r"\s*```\s*", candidate[-1]):
        candidate = candidate[:-1]
    change_notes = "\n".join(lines[notes + 1:]).strip()
    if not candidate:
        return None, None, "metadata_yaml section is empty."
    if not change_notes:
        return "\n".join(candidate), None, "change_notes section is empty."
    return "\n".join(candidate), change_notes, None


def assess_response(package: dict[str, Any], raw: str, research_projection: dict[str, Any] | None = None) -> dict[str, Any]:
    process_id = str((package.get("process") or {}).get("id", ""))
    contract = str(package.get("output_contract", "unknown"))
    result: dict[str, Any] = {"output_contract": contract, "contract_state": "NOT_ASSESSED",
        "process_output_contract": None,
        "contract_error": None, "candidate_yaml": None, "candidate_yaml_digest": None,
        "change_notes": None, "research": None, "source_verification": "NOT_ASSESSED",
        "source_candidate_count": 0, "domain_validation": {"state": "NOT_ASSESSED"}}
    if process_id == "chapter.metadata.generate":
        candidate, notes, error = _metadata_sections(raw)
        result.update(contract_state="INVALID" if error else "VALID", contract_error=error,
            candidate_yaml=candidate, change_notes=notes,
            candidate_yaml_digest=_digest(candidate) if candidate is not None else None)
        result["domain_validation"] = {"state": "NOT_RUN" if error else "PENDING_WRITER"}
    elif process_id == "chapter.research.discover":
        trusted = (isinstance(research_projection, dict)
            and research_projection.get("state") == "VERIFIED"
            and research_projection.get("parser_id") == "capsule.research.dossier.projection"
            and research_projection.get("parser_version") == "1.0.0"
            and research_projection.get("process_id") == process_id
            and research_projection.get("process_version") == str((package.get("process") or {}).get("version"))
            and research_projection.get("process_version") == "1.0"
            and research_projection.get("process_output_contract") == "writer.chapter.research.dossier.v1")
        projected = trusted and research_projection.get("projection_state") == "PROJECTED"
        research = research_projection.get("candidate_projection") if projected else None
        error = (None if projected else research_projection.get("projection_error") if trusted
                 else "Capsule owner projection is unavailable or incompatible.")
        count = len(research.get("research_dossier", [])) if isinstance(research, dict) else 0
        result.update(contract_state="VALID" if projected else "INVALID" if trusted and research_projection.get("projection_state") == "INVALID" else "NOT_ASSESSED", contract_error=error,
            process_output_contract=(research_projection or {}).get("process_output_contract"),
            research=research, source_candidate_count=count,
            source_verification="UNVERIFIED" if trusted else "NOT_ASSESSED",
            domain_validation={"state": "NOT_ASSESSED",
                "reason": "No Writer response-to-Evidence validation adapter is registered."})
    else:
        # Capsule owns retention for every process; unsupported domain contracts remain explicit.
        result["contract_error"] = "No response-contract validator is registered for this process. Raw response was retained."
    return result
