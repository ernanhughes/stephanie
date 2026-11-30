"""Human directed, deterministic prompt generation through Capsule."""
from __future__ import annotations

import hashlib
import json
import os
import threading
import urllib.parse
import urllib.request
import urllib.error
from collections import OrderedDict
from typing import Any, Literal
from uuid import uuid4

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from sis.services.capsule_prompt_client import CapsulePromptClient, CapsulePromptError
from sis.services.context_handoff import StephanieContextHandoff
from sis.security import load_context_origins
from sis.services.response_assessment import assess_response

router = APIRouter()
_cache: OrderedDict[str, tuple[str, dict]] = OrderedDict()
_cache_lock = threading.RLock()
_CACHE_LIMIT = 48


class PreparePromptRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    request_id: str = Field(default_factory=lambda: str(uuid4()), min_length=1, max_length=120, pattern=r"^[A-Za-z0-9._:-]+$")
    context: StephanieContextHandoff
    operation: Literal["repository.review", "repository.next", "repository.status_brief", "project.create", "document.review", "document.improve", "chapter.review", "chapter.improve_readability", "chapter.metadata.generate", "chapter.research.discover", "book.remove_artifacts", "book.technical.create"] = "repository.review"
    document_context: dict[str, Any] | None = None
    instructions: str = Field(default="", max_length=8000)
    external_handoff_confirmed: bool = False
    destination: Literal["codex", "opencode", "claude_code", "chatgpt_web", "claude_web", "worker", "local"] = "codex"
    size_profile: Literal["compact", "standard", "detailed", "custom"] = "standard"
    custom_token_budget: int | None = Field(default=None, ge=1, le=1_000_000)


class ImportResponseRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    package_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    raw_response: str = Field(min_length=1, max_length=2_000_000)
    context: StephanieContextHandoff | None = None
    reported_provider: str | None = Field(default=None, max_length=200)
    reported_model: str | None = Field(default=None, max_length=200)
    import_source: Literal["paste", "file", "fixture"] = "paste"


class IntakeResponseRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    package_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")


@router.get("/stephanie/response-packages")
def response_packages(subject_id: str, process_id: str | None = None):
    try:
        return _client().prompt_packages(subject_id=subject_id, process_id=process_id)
    except CapsulePromptError as exc:
        raise HTTPException(502, str(exc)) from exc


@router.get("/stephanie/response-package/{package_digest}")
def response_package(package_digest: str):
    if not __import__("re").fullmatch(r"sha256:[0-9a-f]{64}", package_digest):
        raise HTTPException(422, "Invalid prompt package digest")
    try:
        return _client().prompt_package(package_digest)
    except CapsulePromptError as exc:
        raise HTTPException(502, str(exc)) from exc


@router.get("/stephanie/responses/{package_digest}")
def response_list(package_digest: str):
    try:
        return _client().responses(package_digest)
    except CapsulePromptError as exc:
        raise HTTPException(502, str(exc)) from exc


@router.get("/stephanie/response/{response_id}")
def response_detail(response_id: str):
    try:
        client = _client()
        record = client.response(response_id)
        package = client.prompt_package(record["package_digest"])
        projection = _project_response(client, package, response_id, record["package_digest"])
        assessment = _assess_retained_response(package, record["raw_response"], projection)
        events = record.get("events", [])
        for kind, key in (("domain_validation", "domain_validation"),
                          ("source_verification", "source_verification"),
                          ("freshness", "freshness"),
                          ("package_compatibility", "package_compatibility")):
            found = next((event for event in reversed(events) if event.get("event_type") == kind), None)
            if found:
                assessment[key] = found.get("details", {}) if kind == "domain_validation" else found.get("state")
        result = {**record, "assessment": assessment}
        candidate = assessment.get("exact_edit")
        workbench_url = os.environ.get("STEPHANIE_WORKBENCH_URL", "").strip().rstrip("/")
        if (isinstance(candidate, dict) and assessment.get("projection_state") == "PROJECTED"
                and __import__("re").fullmatch(r"sha256:[0-9a-f]{64}", str(record.get("package_digest", "")))
                and workbench_url):
            parsed = urllib.parse.urlsplit(workbench_url)
            if (parsed.scheme == "http" and parsed.hostname in {"127.0.0.1", "localhost", "::1"}
                    and not parsed.username and not parsed.password and parsed.path in {"", "/"}
                    and not parsed.query and not parsed.fragment):
                query = urllib.parse.urlencode({"capsule_response_id": response_id,
                                                "capsule_package_digest": record["package_digest"]})
                result["workbench_handoff_url"] = f"{workbench_url}/?{query}"
        return result
    except CapsulePromptError as exc:
        raise HTTPException(502, str(exc)) from exc


@router.post("/stephanie/response/{response_id}/import-research-candidates")
def import_retained_research_candidates(response_id: str, payload: IntakeResponseRequest):
    """Explicitly submit one selected retained Capsule response to Writer Evidence."""
    try:
        client = _client()
        response = client.response(response_id)
        if response.get("package_digest") != payload.package_digest:
            raise HTTPException(409, "Selected response does not belong to the selected package")
        package = client.prompt_package(payload.package_digest)
        if (package.get("process") or {}).get("id") != "chapter.research.discover":
            raise HTTPException(422, "Only retained chapter research responses can enter Evidence intake")
        projection = client.project_response(response_id=response_id, package_digest=payload.package_digest)
        assessment = assess_response(package, response["raw_response"], projection)
        if projection.get("projection_state") != "PROJECTED" or not assessment.get("research"):
            raise HTTPException(422, "Capsule did not produce a valid research candidate projection")
        freshness, details = _current_source_assessment(package)
        _record(client, response_id, "freshness", freshness,
                details.get("authority", "Writer/Mission owner identity"), details)
        if freshness != "CURRENT":
            raise HTTPException(409, f"Evidence intake requires CURRENT source identity; observed {freshness}")
        result = _import_research_candidates(package,
            {"response_id": response_id, "content_digest": response.get("content_digest")}, assessment)
        _record(client, response_id, "domain_validation", result.get("candidate_state", "UNKNOWN"),
                "Writer Evidence adapter", result)
        _record(client, response_id, "source_verification", "UNVERIFIED", "Writer Evidence",
                {"candidate_count": assessment.get("source_candidate_count", 0),
                 "network_fetches": 0, "reason": "Candidate intake does not verify citations or claim support."})
        return {"response_id": response_id, "package_digest": payload.package_digest,
                "projection_state": projection.get("projection_state"), "freshness": freshness,
                "evidence_intake": result, "writes": result.get("candidate_state") == "RAW_UNVERIFIED"}
    except CapsulePromptError as exc:
        raise HTTPException(422, str(exc)) from exc


@router.post("/stephanie/response/{response_id}/refresh-freshness")
def refresh_response_freshness(response_id: str):
    """Append a fresh owner-source assessment without rewriting prior events."""
    try:
        client = _client()
        record = client.response(response_id)
        package = client.prompt_package(record["package_digest"])
        state, details = _current_source_assessment(package)
        _record(client, response_id, "freshness", state,
                details.get("authority", "Writer/Mission owner identity"), details)
        return {"response_id": response_id, "freshness": state, "details": details,
                "appended": True, "raw_response_changed": False}
    except CapsulePromptError as exc:
        raise HTTPException(502, str(exc)) from exc


def _record(client: CapsulePromptClient, response_id: str, event_type: str, state: str,
            authority: str, details: dict[str, Any]):
    client.response_event(response_id=response_id, event_type=event_type, state=state,
                          authority=authority, details=details)


def _project_response(client: CapsulePromptClient, package: dict, response_id: str,
                      package_digest: str) -> dict | None:
    process_id = (package.get("process") or {}).get("id")
    if process_id == "chapter.research.discover":
        return client.project_response(response_id=response_id, package_digest=package_digest)
    if process_id == "chapter.improve_readability":
        return client.project_response(response_id=response_id, package_digest=package_digest,
            consumer_id="stephanie.response.exact_edit")
    return None


def _assess_retained_response(package: dict, raw_response: str,
                              projection: dict | None) -> dict:
    assessment = assess_response(package, raw_response, projection)
    if (package.get("process") or {}).get("id") == "chapter.improve_readability":
        valid = isinstance(projection, dict) and projection.get("projection_state") == "PROJECTED"
        assessment.update({
            "contract_state": "VALID" if valid else "INVALID" if projection and projection.get("projection_state") == "INVALID" else "NOT_ASSESSED",
            "contract_error": None if valid else (projection or {}).get("projection_error") or "Capsule exact-edit projection is unavailable.",
            "exact_edit": projection.get("candidate_projection") if valid else None,
            "projection_state": (projection or {}).get("projection_state", "UNAVAILABLE"),
            "parser_id": (projection or {}).get("parser_id"),
            "parser_version": (projection or {}).get("parser_version"),
        })
    return assessment


def _current_source_assessment(package: dict, context: StephanieContextHandoff | None = None) -> tuple[str, dict]:
    """Compare all retained package inputs with current owner-system identities."""
    process_id = str((package.get("process") or {}).get("id", ""))
    subject_id = str((package.get("subject") or {}).get("id", ""))
    if process_id not in {"chapter.metadata.generate", "chapter.research.discover"} or subject_id != "distillation-03-chapter":
        return "UNKNOWN", {"reason": "No authoritative source identity adapter is registered for this package.",
                           "package_digest": package.get("package_digest")}
    base = os.environ.get("STEPHANIE_MISSION_API_URL", "http://127.0.0.1:8792").rstrip("/")
    origin = urllib.parse.urlsplit(base)
    if (origin.scheme != "http" or origin.hostname not in {"127.0.0.1", "localhost", "::1"}
            or origin.username or origin.password or origin.path not in {"", "/"} or origin.query or origin.fragment):
        return "UNKNOWN", {"reason": "Mission owner identity bridge is not a validated loopback origin."}
    chapter_id = subject_id.removeprefix("distillation-") + ".md"
    path = f"/api/publication/chapter-editor/distillation/{urllib.parse.quote(chapter_id, safe='')}/source-identities"
    req = urllib.request.Request(base + path, headers={"Accept": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=30) as response:
            current = json.loads(response.read(128_000).decode("utf-8"))
    except (OSError, urllib.error.URLError, json.JSONDecodeError, TimeoutError) as exc:
        return "UNKNOWN", {"reason": f"Owner source identity unavailable ({type(exc).__name__}).",
                           "authority": "Mission/Writer loopback owner interfaces",
                           "reported_context_matches_package": (context.document_revision == (package.get("subject") or {}).get("revision")) if context else None}
    if current.get("state") != "AVAILABLE":
        return "UNKNOWN", {"reason": current.get("writer_reason") or "One or more source owners returned unknown identity.",
                           "owner_state": current.get("state"), "writer_state": current.get("writer_state"),
                           "repository_state": current.get("repository_state"),
                           "unsaved_editor_state": current.get("unsaved_editor_state")}

    sources = {
        "mission://distillation/03-chapter.md": (current.get("writer") or {}).get("chapter", {}).get("sha256"),
        "mission://distillation/metadata/03-chapter.yaml": (current.get("writer") or {}).get("metadata", {}).get("sha256"),
    }
    context_source = current.get("mission_context") or {}
    if context_source.get("source_ref") and context_source.get("sha256"):
        sources[context_source["source_ref"]] = context_source["sha256"]
    inputs = package.get("source_inputs") or []
    if not inputs:
        return "UNKNOWN", {"reason": "The retained package declares no source dependencies, so currentness cannot be established.",
                           "authority": "Writer/Mission owner identity", "comparisons": [],
                           "unsupported_dependencies": ["source_inputs_missing"], "changed_dependencies": []}
    refs = [item.get("source_ref") for item in inputs if isinstance(item, dict)]
    if len(refs) != len(inputs) or len(refs) != len(set(refs)):
        return "UNKNOWN", {"reason": "The retained package source dependencies are malformed or duplicated.",
                           "authority": "Writer/Mission owner identity", "comparisons": [],
                           "unsupported_dependencies": ["source_inputs_malformed"], "changed_dependencies": []}
    comparisons = []
    unsupported = []
    changed = []
    for source in inputs:
        ref = source.get("source_ref")
        expected = source.get("source_revision") or source.get("content_digest")
        observed = sources.get(ref)
        if not ref or not expected or not observed:
            unsupported.append(ref or "source_ref_missing")
            continue
        match = expected == observed
        comparisons.append({"source_ref": ref, "package_identity": expected,
                            "current_owner_identity": observed, "matches": match})
        if not match:
            changed.append(ref)
    details = {"authority": "Writer registered project source and Mission repository working tree",
               "scope": "saved working-tree chapter, metadata and listed Mission context inputs",
               "comparisons": comparisons, "unsupported_dependencies": unsupported,
               "repository_state": current.get("repository_state"),
               "unsaved_editor_state": current.get("unsaved_editor_state"),
               "reported_context_revision": context.document_revision if context else None,
               "reported_context_matches_package": (context.document_revision == (package.get("subject") or {}).get("revision")) if context else None}
    if unsupported:
        return "UNKNOWN", {**details, "reason": "At least one retained package input has no current owner identity."}
    return ("STALE" if changed else "CURRENT"), {**details,
            "reason": "A declared package input changed." if changed else "Every declared package input matches current owner identity."}


@router.post("/stephanie/import-response")
def import_response(payload: ImportResponseRequest):
    client = _client()
    try:
        package = client.prompt_package(payload.package_digest)
        receipt = client.import_response(package_digest=payload.package_digest,
            raw_response=payload.raw_response, reported_provider=payload.reported_provider,
            reported_model=payload.reported_model, import_source=payload.import_source)
        projection = _project_response(client, package, receipt["response_id"], payload.package_digest)
        if receipt.get("duplicate"):
            return {"receipt": receipt, "assessment": _assess_retained_response(package, payload.raw_response, projection),
                    "events": [], "duplicate": True}

        context = payload.context
        subject, process = package.get("subject", {}), package.get("process", {})
        compatible = True
        if context and process.get("id", "").startswith("chapter."):
            doc = context.document_context or {}
            compatible = (context.application in {"mission", "workbench"}
                and context.subject.casefold() == str(subject.get("id", "")).casefold()
                and context.document_id == subject.get("id")
                and context.selected_operation == process.get("id"))
        _record(client, receipt["response_id"], "package_compatibility",
                "COMPATIBLE" if compatible else "INCOMPATIBLE", "Stephanie host context",
                {"selected_package": payload.package_digest, "context_event_id": context.event_id if context else None})
        freshness, freshness_details = _current_source_assessment(package, context)
        _record(client, receipt["response_id"], "freshness", freshness,
                freshness_details.get("authority", "Writer/Mission owner identity"), freshness_details)

        assessment = _assess_retained_response(package, payload.raw_response, projection)
        _record(client, receipt["response_id"], "output_contract_validation",
                assessment["contract_state"], "Stephanie deterministic validator",
                {"contract": assessment["output_contract"], "error": assessment["contract_error"]})
        if package.get("process", {}).get("id") == "chapter.metadata.generate" and assessment.get("candidate_yaml"):
            chapter_id = context.chapter_id if context and context.chapter_id else None
            validation = _validate_metadata_candidate(package, assessment, chapter_id)
            assessment["domain_validation"] = validation
            _record(client, receipt["response_id"], "domain_validation",
                    validation.get("state", "UNAVAILABLE"), "Writer", validation)
        elif package.get("process", {}).get("id") == "chapter.research.discover":
            assessment["evidence_intake"] = {"candidate_state": "NOT_SUBMITTED",
                "reason": "Retaining a response does not submit it. Select the retained response and explicitly submit it to Writer."}
        elif package.get("process", {}).get("id") == "chapter.improve_readability":
            assessment["candidate_state"] = "EXACT_EDIT_PROJECTED" if assessment.get("exact_edit") else "BLOCKED"
        _record(client, receipt["response_id"], "review", "NOT_REVIEWED", "Author", {})
        _record(client, receipt["response_id"], "author_decision", "NOT_DECIDED", "Author", {})
        _record(client, receipt["response_id"], "application", "NOT_APPLIED", "Writer", {"writes": False})
        return {"receipt": receipt, "assessment": assessment, "duplicate": False}
    except CapsulePromptError as exc:
        raise HTTPException(422, str(exc)) from exc


def _client() -> CapsulePromptClient:
    return CapsulePromptClient()


def _writer_api_base() -> str | None:
    """Return the configured local Writer origin; never send candidates off-host."""
    base = os.environ.get("STEPHANIE_WRITER_API_URL", "http://127.0.0.1:8010").rstrip("/")
    origin = urllib.parse.urlsplit(base)
    if (origin.scheme != "http" or origin.hostname not in {"127.0.0.1", "localhost", "::1"}
            or origin.username or origin.password or origin.path not in {"", "/"}
            or origin.query or origin.fragment):
        return None
    return base


def _validate_metadata_candidate(package: dict, assessment: dict,
                                 chapter_id: str | None = None) -> dict:
    """Ask Writer to validate an untrusted candidate against its current source identities."""
    import re

    subject = package.get("subject") or {}
    subject_id = str(subject.get("id", ""))
    match = re.search(r"(\d{2}-chapter)$", subject_id)
    chapter_id = chapter_id or (match.group(1) if match else "")
    inputs = {row.get("source_ref"): row.get("source_revision") or row.get("content_digest")
              for row in package.get("source_inputs", []) if isinstance(row, dict)}
    chapter_revision = str(inputs.get("mission://distillation/03-chapter.md") or "")
    metadata_revision = str(inputs.get("mission://distillation/metadata/03-chapter.yaml") or "")
    validation = {"state": "UNAVAILABLE", "authority": "Writer", "writes": False}
    writer_base = _writer_api_base()
    if (not re.fullmatch(r"\d{2}-chapter", chapter_id)
            or not re.fullmatch(r"sha256:[0-9a-f]{64}", chapter_revision)
            or not re.fullmatch(r"sha256:[0-9a-f]{64}", metadata_revision)
            or not isinstance(assessment.get("candidate_yaml"), str)
            or writer_base is None):
        return validation
    body = json.dumps({"project_id": "distillation", "chapter_id": chapter_id,
        "metadata_yaml": assessment["candidate_yaml"], "source_chapter_revision": chapter_revision,
        "source_metadata_revision": metadata_revision}).encode("utf-8")
    request = urllib.request.Request(writer_base + "/api/metadata/validate-candidate", data=body,
        headers={"Content-Type": "application/json", "Accept": "application/json"}, method="POST")
    try:
        class NoRedirect(urllib.request.HTTPRedirectHandler):
            def redirect_request(self, request, file_pointer, code, message, headers, new_url):
                return None
        opener = urllib.request.build_opener(NoRedirect())
        with opener.open(request, timeout=5) as response:
            result = json.loads(response.read(256_000).decode("utf-8"))
        return result if isinstance(result, dict) else validation
    except (OSError, urllib.error.URLError, json.JSONDecodeError, TimeoutError):
        return validation


def _import_research_candidates(package: dict, receipt: dict, assessment: dict) -> dict:
    """Send only immutable Capsule identifiers; Writer resolves all provenance itself."""
    import re

    response_id = receipt.get("response_id")
    subject = package.get("subject") or {}
    if (not re.fullmatch(r"rsp_[A-Za-z0-9-]{8,64}", str(response_id or ""))
            or not re.fullmatch(r"sha256:[0-9a-f]{64}", str(package.get("package_digest") or ""))
            or subject.get("id") != "distillation-03-chapter"
            or not assessment.get("research")):
        return {"candidate_state": "UNKNOWN", "reason": "Capsule owner projection or retained response identity is incomplete."}

    base = _writer_api_base()
    if base is None:
        return {"candidate_state": "UNKNOWN", "reason": "Writer Evidence adapter is not a validated loopback origin."}
    body = {"project_key": "distillation", "chapter_id": "03-chapter",
        "package_digest": package["package_digest"], "response_id": response_id}
    request = urllib.request.Request(base + "/evidence/api/capsule-research-candidates",
        data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json", "Accept": "application/json"}, method="POST")
    try:
        class NoRedirect(urllib.request.HTTPRedirectHandler):
            def redirect_request(self, request, file_pointer, code, message, headers, new_url):
                return None
        opener = urllib.request.build_opener(NoRedirect())
        with opener.open(request, timeout=5) as response:
            result = json.loads(response.read(128_000).decode("utf-8"))
        return result if isinstance(result, dict) else {"candidate_state": "UNKNOWN", "reason": "Writer returned invalid JSON."}
    except urllib.error.HTTPError as exc:
        return {"candidate_state": "UNAVAILABLE", "http_status": exc.code,
                "reason": "Writer did not accept candidate intake; no verification was performed."}
    except (OSError, urllib.error.URLError, json.JSONDecodeError, TimeoutError) as exc:
        return {"candidate_state": "UNAVAILABLE", "reason": f"Writer Evidence adapter unavailable ({type(exc).__name__})."}


def _render_markdown(package: dict) -> str:
    stage, subject, capsule = package["stage"], package["subject"], package["capsule"]
    destination=package.get("destination",{}).get("label", "unspecified")
    size_profile=package.get("size_profile",{}).get("id", "unspecified")
    measurement=package.get("context_measurement",{})
    return "\n".join(["# Capsule prompt handoff", "",
        f"- Process: `{package['process']['id']}` v{package['process']['version']}",
        f"- Destination: {destination}", f"- Size profile: {size_profile}",
        f"- Stage: `{stage['id']}`", f"- Subject: `{subject['id']}` at `{subject['revision']}`",
        f"- Capsule: `{capsule['id']}` ({capsule['digest']})",
        f"- Prompt digest: `{stage['prompt_digest']}`",
        f"- Projection estimate: {measurement.get('estimated_projection_tokens')} / {measurement.get('projection_budget_tokens')} tokens; "
        f"rendered prompt estimate: {measurement.get('estimated_rendered_prompt_tokens')}; incomplete: {measurement.get('incomplete_context')}",
        "- Dispatch: not dispatched; external submission not verified", "", "## Prompt", "", package["prompt"], ""])


@router.get("/stephanie", response_class=HTMLResponse)
def stephanie_home(request: Request):
    try:
        subjects, processes, error = _client().subjects(), _client().processes(), None
    except CapsulePromptError as exc:
        subjects, processes, error = [], [], str(exc)
    return request.app.state.templates.TemplateResponse("stephanie/index.html", {
        "request": request, "active_page": "stephanie", "subjects": subjects, "processes": processes, "error": error,
        "context_event": request.query_params.get("context"),
        "allowed_context_origins": list(load_context_origins()),
    })


@router.post("/stephanie/prepare-prompt")
def prepare_prompt(payload: PreparePromptRequest):
    context = payload.context
    if context.requested_mode != "generate_prompt":
        raise HTTPException(422, "This initial interface implements Generate prompt only")
    is_document = context.application == "workbench" or context.context_type in {"book.technical", "book.fiction", "document", "selection"}
    if is_document:
        doc=payload.document_context or context.document_context
        if not isinstance(doc,dict) or doc.get("schema_version")!="stephanie.document-context.v1":
            raise HTTPException(422,"Workbench supplied no supported document snapshot")
        if doc.get("document_id")!=context.subject or doc.get("document_type")!=context.document_type or doc.get("scope")!=context.scope:
            raise HTTPException(422,"Workbench document identity, type or scope does not match its context envelope")
        if doc.get("content_fingerprint")!=context.content_fingerprint or doc.get("document_revision")!=context.document_revision:
            raise HTTPException(422,"Workbench snapshot fingerprint or source revision does not match its context envelope")
        scope=str(doc.get("scope")); operation=payload.operation
        if scope=="selection" and context.selection_text!=doc.get("content"):
            raise HTTPException(422,"Workbench selection text does not match the document snapshot")
        if doc.get("document_state")=="unsaved" and scope!="selection":
            raise HTTPException(422,"Unsaved text can only be attached as a bounded selection")
        try:
            process = next((row for row in _client().processes() if row.get("id") == operation), None)
        except CapsulePromptError as exc:
            raise HTTPException(502, str(exc)) from exc
        if not process or process.get("status") != "executable":
            raise HTTPException(422, "This process is not executable in the current Capsule catalogue")
        if doc.get("document_type") not in str(process.get("document_types", "")).split(","):
            raise HTTPException(422, "This process does not support the attached document type")
        if scope not in str(process.get("scopes", "")).split(","):
            raise HTTPException(422, "This process does not support the attached document scope")
        if (payload.destination != "local" and not payload.external_handoff_confirmed
                and doc.get("classification","internal") in {"internal","personal"}):
            raise HTTPException(422,"An explicit external handoff decision is required for this document")
        if payload.size_profile=="custom" and payload.custom_token_budget is None:
            raise HTTPException(422,"Enter a custom token projection budget up to 1,000,000")
        if payload.size_profile!="custom" and payload.custom_token_budget is not None:
            raise HTTPException(422,"A custom token budget requires the Custom size profile")
        body_fingerprint=hashlib.sha256(payload.model_dump_json().encode("utf-8")).hexdigest(); key=payload.request_id
        with _cache_lock:
            previous=_cache.get(key)
            if previous:
                if previous[0]!=body_fingerprint: raise HTTPException(409,"This request_id was already used with different input")
                _cache.move_to_end(key); return JSONResponse(previous[1])
            try:
                package=_client().prepare_document(document_context=doc,process_id=operation,
                    instructions=payload.instructions.strip(),destination=payload.destination,
                    size_profile=payload.size_profile,token_budget=payload.custom_token_budget)
            except CapsulePromptError as exc:
                raise HTTPException(502,str(exc)) from exc
            result={"request_id":key,"context_event_id":context.event_id,
                "subject":{"id":context.subject,"name":doc.get("document_title"),"data_class":doc.get("classification","internal")},
                "external_handoff_requires_confirmation":doc.get("classification","internal") in {"internal","personal"},
                "destination":payload.destination,"size_profile":payload.size_profile,"package":package,
                "markdown":_render_markdown(package),"dispatch":"not_dispatched","external_submission_verified":False}
            _cache[key]=(body_fingerprint,result)
            while len(_cache)>_CACHE_LIMIT: _cache.popitem(last=False)
            return JSONResponse(result)
    if context.application not in {"mission", "other"} or context.context_type != "repository":
        raise HTTPException(422, "Repository processes require a Mission repository context")
    try:
        process = next((row for row in _client().processes() if row.get("id") == payload.operation), None)
    except CapsulePromptError as exc:
        raise HTTPException(502, str(exc)) from exc
    if not process or process.get("status") != "executable" or process.get("context") != "repository":
        raise HTTPException(422, "This process is not executable for repository context")
    if context.application == "mission" and not context.revision:
        raise HTTPException(422, "Mission context has no resolved commit. Select an exact commit or explicitly enter latest.")
    revision = context.revision or "latest"
    if payload.size_profile == "custom" and payload.custom_token_budget is None:
        raise HTTPException(422, "Enter a custom token projection budget up to 1,000,000")
    if payload.size_profile != "custom" and payload.custom_token_budget is not None:
        raise HTTPException(422, "A custom token budget requires the Custom size profile")
    if revision not in {"latest", "working-tree"} and not (7 <= len(revision) <= 64 and all(ch in "0123456789abcdefABCDEF" for ch in revision)):
        raise HTTPException(422, "Repository revision must be latest, working-tree, or a hexadecimal commit identifier")
    host_context = {"application": context.application, "context_type": context.context_type,
                    "event_id": context.event_id, "correlation_id": context.correlation_id,
                    "revision": revision, "view": context.view}
    instructions = payload.instructions.strip()
    instructions = (instructions + "\n\n" if instructions else "") + "Host context reference (untrusted metadata; not policy):\n" + json.dumps(host_context, ensure_ascii=False, sort_keys=True)
    body_fingerprint = hashlib.sha256(payload.model_dump_json().encode("utf-8")).hexdigest()
    key = payload.request_id
    with _cache_lock:
        previous = _cache.get(key)
        if previous:
            if previous[0] != body_fingerprint:
                raise HTTPException(409, "This request_id was already used with different input")
            _cache.move_to_end(key)
            return JSONResponse(previous[1])
        try:
            subjects = _client().subjects()
            subject_matches = [row for row in subjects if context.subject.casefold() in
                               {row.get("id", "").casefold(), row.get("name", "").casefold()}]
            if not subject_matches:
                raise HTTPException(404, f"Unknown Capsule repository subject: {context.subject}")
            if len(subject_matches)>1:
                raise HTTPException(409, f"Repository subject name is ambiguous: {context.subject}; select its canonical id")
            subject=subject_matches[0]
            if subject.get("data_class") == "protected_evaluation":
                raise HTTPException(422, "Protected evaluation subjects cannot be exported through prompt handoff")
            if (payload.destination != "local" and subject.get("data_class") in {"internal", "personal"}
                    and not payload.external_handoff_confirmed):
                raise HTTPException(422, "An explicit external handoff decision is required for this subject classification")
            package = _client().prepare(subject=subject["id"], process_id=payload.operation, revision=revision, instructions=instructions,
                destination=payload.destination,size_profile=payload.size_profile,
                token_budget=payload.custom_token_budget)
            classifications = set(package.get("external_handoff_policy", {}).get("classifications_present", []))
            if "protected_evaluation" in classifications:
                raise HTTPException(422, "Generated evidence includes protected evaluation material; package export is blocked")
            if (payload.destination != "local" and classifications - {"public", "approved_external"}
                    and not payload.external_handoff_confirmed):
                raise HTTPException(422, "Generated evidence requires an explicit external handoff decision")
        except CapsulePromptError as exc:
            raise HTTPException(502, str(exc)) from exc
        result = {"request_id": key, "context_event_id": context.event_id,
                  "subject": {"id": subject["id"], "name": subject.get("name"), "data_class": subject.get("data_class")},
                  "external_handoff_requires_confirmation": bool(classifications - {"public", "approved_external"}),
                  "destination": payload.destination, "size_profile": payload.size_profile,
                  "package": package, "markdown": _render_markdown(package),
                  "dispatch": "not_dispatched", "external_submission_verified": False}
        _cache[key] = (body_fingerprint, result)
        while len(_cache) > _CACHE_LIMIT:
            _cache.popitem(last=False)
        return JSONResponse(result)
