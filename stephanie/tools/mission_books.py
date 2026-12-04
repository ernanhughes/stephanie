from __future__ import annotations

import re
import asyncio
import hashlib
import httpx
from typing import Any
from urllib.parse import quote

from sis.services.mission_project_context import MissionProjectContext
from stephanie.tools.protocol import ToolSpec, tool

_ID = re.compile(r"^[A-Za-z0-9._-]{1,120}$")
_CHAPTER_ID = re.compile(r"^[A-Za-z0-9._-]{1,256}$")
_REF = re.compile(r"^[A-Za-z0-9._:-]{1,128}$")
_MISSION_CONFIG: dict[str, Any] = {}


def configure_mission_context(config: dict[str, Any]) -> None:
    global _MISSION_CONFIG
    _MISSION_CONFIG = dict(config)


def _context() -> MissionProjectContext:
    return MissionProjectContext(_MISSION_CONFIG)


def _books(context: MissionProjectContext) -> list[dict[str, Any]]:
    result = context._get("/api/books/writer-registry")
    if not isinstance(result, dict) or not isinstance(result.get("books"), list):
        raise ValueError("Mission returned an invalid Writer book registry")
    return [
        {
            "project_id": item["project_id"],
            "title": str(item.get("title") or item["project_id"])[:320],
            "available": bool(item.get("available")),
            "chapter_count": item.get("chapter_count"),
            "profile": item.get("profile"),
            "publication_status": item.get("publication_status"),
        }
        for item in result["books"]
        if isinstance(item, dict) and isinstance(item.get("project_id"), str)
    ]


def _registered(context: MissionProjectContext, project_id: str) -> dict[str, Any]:
    if not _ID.fullmatch(project_id or ""):
        raise ValueError("Invalid Mission book project identifier")
    item = next((book for book in _books(context) if book["project_id"] == project_id), None)
    if item is None or not item["available"]:
        raise ValueError("Mission book is unknown or unavailable in the Writer registry")
    return item


def _book(context: MissionProjectContext, project_id: str) -> dict[str, Any]:
    registered = _registered(context, project_id)
    raw = context._get(f"/api/living-book/projects/{quote(project_id, safe='._-')}/book")
    if not isinstance(raw, dict) or not isinstance(raw.get("chapters"), list):
        raise ValueError("Mission returned an invalid current-book record")
    source = raw.get("source") if isinstance(raw.get("source"), dict) else {}
    capture_ref = source.get("capture_ref")
    chapters = [
        {key: chapter.get(key) for key in ("chapter_id", "title", "order", "word_count", "sha256", "status")}
        for chapter in raw["chapters"] if isinstance(chapter, dict)
    ]
    return {
        "registered": registered,
        "book_id": raw.get("id"),
        "capture_ref": capture_ref if isinstance(capture_ref, str) and capture_ref else None,
        "source_status": source.get("status"),
        "ready": bool(raw.get("ready")),
        "chapters": chapters,
    }


@tool(ToolSpec(
    name="mission_list_registered_books", version="1.0.0",
    summary="List books from Mission's Writer registry. Read only; returns IDs and availability, never paths.",
    input_schema={"type": "object", "properties": {}, "additionalProperties": False},
    requires_services=["mission"], tags=["mission", "books", "read-only"], timeout_s=10.0,
))
async def mission_list_registered_books(params: dict[str, Any]) -> dict[str, Any]:
    del params
    books = await asyncio.to_thread(_books, _context())
    # A full registry row includes operational metadata that is irrelevant to
    # book discovery and can crowd tool-result continuation context. Return
    # only stable identifiers and labels; follow-up tools resolve exact IDs.
    compact = [{"project_id": item["project_id"], "title": item["title"]} for item in books]
    return {"source": "Mission Writer registry", "count": len(compact), "books": compact}


def _editorial_binding(params: dict[str, Any]) -> tuple[MissionProjectContext, dict[str, Any]]:
    context = _context()
    project_id, chapter_id = str(params.get("project_id") or ""), str(params.get("chapter_id") or "")
    if not _ID.fullmatch(project_id) or not _CHAPTER_ID.fullmatch(chapter_id):
        raise ValueError("Editorial work requires a registered project and chapter ID")
    status = context._get(f"/api/living-book/projects/{quote(project_id, safe='._-')}")
    book = status.get("book") if isinstance(status, dict) else None
    source = book.get("source") if isinstance(book, dict) else None
    if status.get("state") != "ready" or not isinstance(source, dict) or source.get("status") != "current":
        raise ValueError("The registered ALIVE source is unavailable or stale")
    record = context._get(
        f"/api/living-book/projects/{quote(project_id, safe='._-')}/chapters/{quote(chapter_id, safe='._-')}"
    )
    markdown = record.get("markdown") if isinstance(record, dict) else None
    digest = record.get("sha256") if isinstance(record, dict) else None
    if not isinstance(markdown, str) or not isinstance(digest, str):
        raise ValueError("Mission did not return current chapter content")
    if not (source.get("capture_ref") and source.get("mode") in {"live", "pinned"}):
        raise ValueError("The current ALIVE capture cannot bind editorial work")
    start, end = params.get("start"), params.get("end")
    if not isinstance(start, int) or not isinstance(end, int) or start < 0 or end <= start or end > len(markdown) or end - start > 6000:
        raise ValueError("The requested editorial source span is invalid or too large")
    selected = markdown[start:end]
    binding = {"project_id": project_id, "chapter_id": chapter_id,
               "capture_ref": source["capture_ref"], "source_mode": source["mode"],
               "source_sha256": digest, "start": start, "end": end,
               "selected_text": selected,
               "selected_sha256": hashlib.sha256(selected.encode()).hexdigest()}
    return context, binding


def _post_mission(context: MissionProjectContext, path: str, payload: dict[str, Any], *, headers=None) -> dict[str, Any]:
    with httpx.Client(timeout=180.0, trust_env=False, follow_redirects=False) as client:
        response = client.post(f"{context.base_url}{path}", json=payload, headers=headers or {})
    if not response.is_success:
        try:
            detail = response.json().get("detail", {})
            message = detail.get("message") if isinstance(detail, dict) else detail
        except Exception:
            message = None
        raise ValueError(f"Mission editorial operation failed ({response.status_code}): {str(message or 'request rejected')[:300]}")
    result = response.json()
    if not isinstance(result, dict):
        raise ValueError("Mission editorial operation returned an invalid response")
    return result


def _editorial_budget(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        return {}
    return {key: value[key] for key in ("cap_usd", "estimated_usd", "reserved_usd")
            if isinstance(value.get(key), (int, float))}


def _editorial_worker(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        return {}
    compact: dict[str, Any] = {}
    for key in ("execution_id", "status"):
        if isinstance(value.get(key), str):
            compact[key] = value[key]
    for key in ("requested", "observed"):
        record = value.get(key)
        if isinstance(record, dict):
            compact[key] = {field: record[field] for field in ("route", "provider", "model", "id")
                             if isinstance(record.get(field), str)}
    cost = value.get("cost")
    if isinstance(cost, dict):
        compact["cost"] = {key: cost[key] for key in ("low_usd", "high_usd", "amount", "currency", "kind")
                           if cost.get(key) is not None}
    return compact


def _compact_editorial_result(operation: str, value: dict[str, Any]) -> dict[str, Any]:
    """Keep the source, candidate/proposal and Worker receipt needed for chat continuation."""
    source = value.get("source") if isinstance(value.get("source"), dict) else {}
    compact: dict[str, Any] = {key: value[key] for key in ("task_id", "operation", "status", "worker_request_id",
                                                             "candidate_sha256", "review_studio_url")
                               if isinstance(value.get(key), str)}
    if source:
        compact["source"] = {key: source[key] for key in ("sha256", "capture_ref", "source_mode")
                              if source.get(key) is not None}
    if operation == "generate":
        selection = value.get("selection")
        if isinstance(selection, dict):
            compact["selection"] = {key: selection[key] for key in ("start", "end", "selected_sha256")
                                     if selection.get(key) is not None}
        compact["worker"] = _editorial_worker(value.get("worker"))
        compact["candidates"] = [
            {key: item[key] for key in ("candidate_id", "text", "rationale", "status", "sha256")
             if item.get(key) is not None}
            for item in value.get("candidates", []) if isinstance(item, dict)
        ][:3]
    elif operation == "critique":
        compact["worker"] = _editorial_worker(value.get("critic"))
        critique = value.get("critique")
        if isinstance(critique, dict):
            compact["critique"] = {"issues": [str(item)[:500] for item in critique.get("issues", [])[:8]],
                                   "meaning_preserved": critique.get("meaning_preserved"),
                                   "protected_content_preserved": critique.get("protected_content_preserved"),
                                   "clarity": critique.get("clarity"),
                                   "technical_accuracy": critique.get("technical_accuracy"),
                                   "reader_comprehension": critique.get("reader_comprehension"),
                                   "authorial_voice": critique.get("authorial_voice"),
                                   "formatting": critique.get("formatting"),
                                   "genuinely_preferable": critique.get("genuinely_preferable"),
                                   "recommendation": critique.get("recommendation")}
    elif operation == "proposal":
        for key in ("generation", "critique"):
            record = value.get(key)
            if isinstance(record, dict):
                compact[key] = {field: record[field] for field in ("worker_request_id", "model", "candidate_sha256")
                                if record.get(field) is not None}
        workbench = value.get("workbench") if isinstance(value.get("workbench"), dict) else {}
        proposal = workbench.get("proposal") if isinstance(workbench.get("proposal"), dict) else {}
        compact["workbench"] = {"conversation_id": workbench.get("conversation_id"),
                                 "proposal": {key: proposal[key] for key in ("id", "status", "path", "created_at")
                                              if proposal.get(key) is not None}}
    compact["budget"] = _editorial_budget(value.get("budget"))
    return compact


@tool(ToolSpec(
    name="mission_generate_review_studio_alternatives", version="1.0.0",
    summary="Generate three source-bound editorial alternatives through Mission Review Studio and Worker. This does not save or apply a proposal.",
    input_schema={"type": "object", "properties": {
        "project_id": {"type": "string", "pattern": "^[A-Za-z0-9._-]{1,120}$"},
        "chapter_id": {"type": "string", "pattern": "^[A-Za-z0-9._-]{1,256}$"},
        "start": {"type": "integer", "minimum": 0}, "end": {"type": "integer", "minimum": 1},
        "idempotency_key": {"type": "string", "pattern": "^[A-Za-z0-9._:-]{8,64}$"},
        "instruction": {"type": "string", "maxLength": 1200}},
        "required": ["project_id", "chapter_id", "start", "end", "idempotency_key"], "additionalProperties": False},
    requires_services=["mission"], tags=["mission", "editorial", "read-only", "worker"], timeout_s=190.0,
))
async def mission_generate_review_studio_alternatives(params: dict[str, Any]) -> dict[str, Any]:
    context, binding = await asyncio.to_thread(_editorial_binding, params)
    payload = {**binding, "idempotency_key": params["idempotency_key"], "operation": "alternatives",
               "instruction": str(params.get("instruction") or "")[:1200]}
    result = await asyncio.to_thread(_post_mission, context, "/api/editorial-ai/generate", payload)
    return _compact_editorial_result("generate", result)


@tool(ToolSpec(
    name="mission_critique_review_studio_candidate", version="1.0.0",
    summary="Request a source-bound independent Worker critique for one Review Studio alternative; this is advice, not acceptance.",
    input_schema={"type": "object", "properties": {
        "project_id": {"type": "string", "pattern": "^[A-Za-z0-9._-]{1,120}$"},
        "chapter_id": {"type": "string", "pattern": "^[A-Za-z0-9._-]{1,256}$"},
        "start": {"type": "integer", "minimum": 0}, "end": {"type": "integer", "minimum": 1},
        "idempotency_key": {"type": "string", "pattern": "^[A-Za-z0-9._:-]{8,64}$"},
        "candidate": {"type": "string", "minLength": 1, "maxLength": 16000}},
        "required": ["project_id", "chapter_id", "start", "end", "idempotency_key", "candidate"], "additionalProperties": False},
    requires_services=["mission"], tags=["mission", "editorial", "worker"], timeout_s=190.0,
))
async def mission_critique_review_studio_candidate(params: dict[str, Any]) -> dict[str, Any]:
    context, binding = await asyncio.to_thread(_editorial_binding, params)
    result = await asyncio.to_thread(_post_mission, context, "/api/editorial-ai/critique",
        {**binding, "idempotency_key": params["idempotency_key"], "candidate": params["candidate"]})
    return _compact_editorial_result("critique", result)


@tool(ToolSpec(
    name="mission_retain_pending_review_studio_proposal", version="1.0.0",
    summary="Retain an explicitly user-selected Review Studio alternative as a durable pending Workbench proposal. Never approves, applies, undoes, or publishes.",
    input_schema={"type": "object", "properties": {
        "project_id": {"type": "string", "pattern": "^[A-Za-z0-9._-]{1,120}$"},
        "chapter_id": {"type": "string", "pattern": "^[A-Za-z0-9._-]{1,256}$"},
        "start": {"type": "integer", "minimum": 0}, "end": {"type": "integer", "minimum": 1},
        "idempotency_key": {"type": "string", "pattern": "^[A-Za-z0-9._:-]{8,64}$"},
        "instruction": {"type": "string", "minLength": 1, "maxLength": 1200}, "replacement": {"type": "string", "minLength": 1, "maxLength": 16000},
        "generation_worker_request_id": {"type": "string", "minLength": 1, "maxLength": 128},
        "generation_candidate_sha256": {"type": "string", "pattern": "^[a-fA-F0-9]{64}$"},
        "critique_worker_request_id": {"type": "string", "minLength": 1, "maxLength": 128},
        "critique_candidate_sha256": {"type": "string", "pattern": "^[a-fA-F0-9]{64}$"}},
        "required": ["project_id", "chapter_id", "start", "end", "idempotency_key", "instruction", "replacement",
                     "generation_worker_request_id", "generation_candidate_sha256", "critique_worker_request_id", "critique_candidate_sha256"],
        "additionalProperties": False},
    requires_services=["mission"], tags=["mission", "editorial", "proposal", "pending-only"], timeout_s=30.0,
))
async def mission_retain_pending_review_studio_proposal(params: dict[str, Any]) -> dict[str, Any]:
    context, binding = await asyncio.to_thread(_editorial_binding, params)
    result = await asyncio.to_thread(_post_mission, context, "/api/editorial-ai/service/proposals",
        {**binding, "idempotency_key": params["idempotency_key"], "instruction": str(params.get("instruction") or "")[:1200],
         # Critique binds to the stripped candidate; normalize boundary
         # whitespace before admission so the exact reviewed hash is retained.
         "replacement": str(params["replacement"]).strip(),
         "generation_worker_request_id": params["generation_worker_request_id"],
         "generation_candidate_sha256": params["generation_candidate_sha256"],
         "critique_worker_request_id": params["critique_worker_request_id"],
         "critique_candidate_sha256": params["critique_candidate_sha256"]},
        headers={"X-Mission-Service-Caller": "stephanie"})
    workbench = result.get("workbench") if isinstance(result.get("workbench"), dict) else {}
    proposal = workbench.get("proposal") if isinstance(workbench.get("proposal"), dict) else {}
    conversation_id, proposal_id = workbench.get("conversation_id"), proposal.get("id")
    result["review_studio_url"] = (f"http://127.0.0.1:8790/review-studio?project={quote(binding['project_id'], safe='')}&chapter={quote(binding['chapter_id'], safe='')}&proposal_conversation_id={quote(str(conversation_id), safe='')}&proposal_id={quote(str(proposal_id), safe='')}")
    return _compact_editorial_result("proposal", result)


@tool(ToolSpec(
    name="mission_resolve_registered_book", version="1.0.0",
    summary="Resolve a title or exact project ID to one registered Mission book.",
    input_schema={"type": "object", "properties": {"query": {"type": "string", "minLength": 1, "maxLength": 160}}, "required": ["query"], "additionalProperties": False},
    requires_services=["mission"], tags=["mission", "books", "read-only"], timeout_s=10.0,
))
async def mission_resolve_registered_book(params: dict[str, Any]) -> dict[str, Any]:
    query = str(params.get("query") or "").strip().casefold()
    if not query or len(query) > 160:
        raise ValueError("A book title or registered project ID is required")
    books = await asyncio.to_thread(_books, _context())
    exact = [book for book in books if query in {book["project_id"].casefold(), book["title"].casefold()}]
    matches = exact or [book for book in books if query in book["title"].casefold()]
    if len(matches) != 1:
        raise ValueError("No registered book matched that title or ID" if not matches else "The book title is ambiguous; use its registered project ID")
    return matches[0]


@tool(ToolSpec(
    name="mission_list_book_chapters", version="1.0.0",
    summary="List current chapter identities for a registered Mission book.",
    input_schema={"type": "object", "properties": {"project_id": {"type": "string", "pattern": "^[A-Za-z0-9._-]{1,120}$"}}, "required": ["project_id"], "additionalProperties": False},
    requires_services=["mission"], tags=["mission", "chapters", "read-only"], timeout_s=10.0,
))
async def mission_list_book_chapters(params: dict[str, Any]) -> dict[str, Any]:
    item = await asyncio.to_thread(_book, _context(), str(params.get("project_id") or ""))
    # Chapter identifiers, titles and status are enough to select a chapter;
    # the read/search operations revalidate its digest against the current
    # capture. Omitting every per-chapter digest keeps large books inside the
    # bounded conversational tool-result contract.
    chapters = item.get("chapters") if isinstance(item.get("chapters"), list) else []
    return {
        **{key: item.get(key) for key in ("registered", "book_id", "capture_ref", "source_status", "ready")},
        "chapter_count": len(chapters),
        "chapters": [{key: chapter.get(key) for key in ("chapter_id", "title", "status")
                      if isinstance(chapter, dict) and chapter.get(key) is not None}
                     for chapter in chapters],
    }


@tool(ToolSpec(
    name="mission_read_current_chapter", version="1.0.0",
    summary="Read current ALIVE-backed chapter identity and freshness metadata only; use mission_search_current_chapter for passages. Never accepts a path.",
    input_schema={"type": "object", "properties": {
        "project_id": {"type": "string", "pattern": "^[A-Za-z0-9._-]{1,120}$"},
        "chapter_id": {"type": "string", "pattern": "^[A-Za-z0-9._-]{1,256}$"}},
        "required": ["project_id", "chapter_id"], "additionalProperties": False},
    requires_services=["mission"], tags=["mission", "chapters", "read-only"], timeout_s=15.0,
))
async def mission_read_current_chapter(params: dict[str, Any]) -> dict[str, Any]:
    context = _context()
    project_id = str(params.get("project_id") or "")
    chapter_id = str(params.get("chapter_id") or "")
    book = await asyncio.to_thread(_book, context, project_id)
    if not _CHAPTER_ID.fullmatch(chapter_id):
        raise ValueError("Invalid registered chapter identifier")
    chapter = next((item for item in book["chapters"] if item.get("chapter_id") == chapter_id), None)
    if chapter is None:
        raise ValueError("Chapter is not registered under the selected book")
    if book["source_status"] != "current" or not book.get("capture_ref") or chapter.get("status") != "current":
        return {"available": False, "state": "stale_or_unavailable", "chapter": chapter,
                "capture_ref": book["capture_ref"]}
    raw = await asyncio.to_thread(context._get,
        f"/api/living-book/projects/{quote(project_id, safe='._-')}/chapters/{quote(chapter_id, safe='._-')}"
    )
    if not isinstance(raw, dict) or not isinstance(raw.get("markdown"), str):
        raise ValueError("Mission did not return current chapter text")
    after = await asyncio.to_thread(_book, context, project_id)
    markdown_digest = hashlib.sha256(raw["markdown"].encode()).hexdigest()
    if (raw.get("sha256") != chapter.get("sha256") or
            (raw.get("markdown_sha256") and raw.get("markdown_sha256") != markdown_digest) or
            after.get("capture_ref") != book.get("capture_ref") or
            after.get("source_status") != "current" or
            not any(item.get("chapter_id") == chapter_id and item.get("status") == "current" and item.get("sha256") == chapter.get("sha256") for item in after["chapters"])):
        return {"available": False, "state": "source_changed_during_read", "chapter": chapter,
                "capture_ref": book["capture_ref"]}
    return {
        "available": True, "state": "current", "project_id": project_id,
        "book_id": book["book_id"], "chapter_id": chapter_id,
        "title": raw.get("title") or chapter.get("title"),
        "capture_ref": book["capture_ref"], "source_sha256": raw.get("sha256"),
        "content_sha256": markdown_digest,
        "word_count": chapter.get("word_count"), "character_count": len(raw["markdown"]),
        "state": "current; use mission_search_current_chapter for bounded passages",
    }


@tool(ToolSpec(
    name="mission_search_current_chapter", version="1.0.0",
    summary="Retrieve up to three short passages from one current registered chapter with source identity and character offsets.",
    input_schema={"type": "object", "properties": {
        "project_id": {"type": "string", "pattern": "^[A-Za-z0-9._-]{1,120}$"},
        "chapter_id": {"type": "string", "pattern": "^[A-Za-z0-9._-]{1,256}$"},
        "query": {"type": "string", "minLength": 1, "maxLength": 240}},
        "required": ["project_id", "chapter_id", "query"], "additionalProperties": False},
    requires_services=["mission"], tags=["mission", "passages", "read-only"], timeout_s=20.0,
))
async def mission_search_current_chapter(params: dict[str, Any]) -> dict[str, Any]:
    context = _context()
    project_id, chapter_id = str(params["project_id"]), str(params["chapter_id"])
    query = str(params["query"]).strip()
    result = await mission_read_current_chapter({"project_id": project_id, "chapter_id": chapter_id})
    if result.get("available") is not True:
        return {key: result.get(key) for key in ("available", "state", "project_id", "chapter_id", "capture_ref")}
    raw = await asyncio.to_thread(context._get,
        f"/api/living-book/projects/{quote(project_id, safe='._-')}/chapters/{quote(chapter_id, safe='._-')}"
    )
    markdown_digest = hashlib.sha256(raw["markdown"].encode()).hexdigest()
    if raw.get("sha256") != result.get("source_sha256") or markdown_digest != result.get("content_sha256") or (raw.get("markdown_sha256") and raw.get("markdown_sha256") != markdown_digest):
        return {"available": False, "state": "source_changed_during_read", "project_id": project_id, "chapter_id": chapter_id}
    final_book = await asyncio.to_thread(_book, context, project_id)
    if (final_book.get("capture_ref") != result.get("capture_ref") or final_book.get("source_status") != "current" or
            not any(item.get("chapter_id") == chapter_id and item.get("status") == "current" and item.get("sha256") == result.get("source_sha256") for item in final_book["chapters"])):
        return {"available": False, "state": "source_changed_during_read", "project_id": project_id, "chapter_id": chapter_id}
    text = raw["markdown"]
    paragraphs = []
    offset = 0
    for block in re.split(r"\n\s*\n", text):
        block_start = text.find(block, offset)
        block_end = block_start + len(block)
        offset = block_end
        if block.strip():
            leading = len(block) - len(block.lstrip())
            trailing = len(block) - len(block.rstrip())
            start = block_start + leading
            end = block_end - trailing
            paragraphs.append((start, end, text[start:end]))
    terms = [term.casefold() for term in re.findall(r"[\w'-]{3,}", query)]
    ranked = sorted(paragraphs, key=lambda row: sum(row[2].casefold().count(term) for term in terms), reverse=True)
    selected = [row for row in ranked if any(term in row[2].casefold() for term in terms)][:3]
    if not selected:
        selected = ranked[:1]
    passages, remaining = [], 1800
    for start, end, body in selected:
        excerpt = body[:min(1800, remaining)]
        if not excerpt:
            break
        passages.append({"start_char": start, "end_char": min(end, start + len(excerpt)), "text": excerpt,
                         "truncated": len(excerpt) < len(body)})
        remaining -= len(excerpt)
    return {"available": True, "state": "current", "project_id": project_id, "book_id": result["book_id"],
            "chapter_id": chapter_id, "capture_ref": result["capture_ref"], "source_sha256": result["source_sha256"],
            "content_sha256": result["content_sha256"], "query": query, "passages": passages,
            "returned_characters": 1800 - remaining}


@tool(ToolSpec(
    name="mission_get_current_writer_findings", version="1.0.0",
    summary="Read bounded Writer quality findings for a registered current chapter without running a review.",
    input_schema={"type": "object", "properties": {
        "project_id": {"type": "string", "pattern": "^[A-Za-z0-9._-]{1,120}$"},
        "chapter_id": {"type": "string", "pattern": "^[A-Za-z0-9._-]{1,256}$"}},
        "required": ["project_id", "chapter_id"], "additionalProperties": False},
    requires_services=["mission"], tags=["mission", "writer", "findings", "read-only"], timeout_s=15.0,
))
async def mission_get_current_writer_findings(params: dict[str, Any]) -> dict[str, Any]:
    context = _context()
    project_id, chapter_id = str(params["project_id"]), str(params["chapter_id"])
    book = await asyncio.to_thread(_book, context, project_id)
    chapter = next((item for item in book["chapters"] if item.get("chapter_id") == chapter_id), None)
    if chapter is None:
        raise ValueError("Chapter is not registered under the selected book")
    if book.get("source_status") != "current" or not book.get("capture_ref") or chapter.get("status") != "current":
        return {"available": False, "state": "stale_or_unavailable", "project_id": project_id,
                "chapter_id": chapter_id, "capture_ref": book.get("capture_ref")}
    quality = await asyncio.to_thread(context._get,
        f"/api/living-book/projects/{quote(project_id, safe='._-')}/quality",
        params={"chapter_id": chapter_id})
    after = await asyncio.to_thread(_book, context, project_id)
    if (after.get("capture_ref") != book.get("capture_ref") or after.get("source_status") != "current" or
            not any(item.get("chapter_id") == chapter_id and item.get("status") == "current" and item.get("sha256") == chapter.get("sha256") for item in after["chapters"])):
        return {"available": False, "state": "source_changed_during_read", "project_id": project_id,
                "chapter_id": chapter_id}
    measures = quality.get("measures", []) if isinstance(quality, dict) else []
    writer_measures = [item for item in measures if isinstance(item, dict) and str(item.get("id", "")).startswith("mission.writer.")]
    evaluation_measure = next((item for item in writer_measures if item.get("id") == "mission.writer.evaluations"), {})
    readability_measure = next((item for item in writer_measures if item.get("id") == "mission.writer.readability"), {})
    value = evaluation_measure.get("value") if isinstance(evaluation_measure.get("value"), dict) else {}
    evaluations = value.get("evaluations") if isinstance(value.get("evaluations"), list) else []
    current_evaluations = [item for item in evaluations if isinstance(item, dict) and str(item.get("freshness", "")).upper() == "CURRENT"]
    findings = []
    for evaluation in current_evaluations[:5]:
        rows = evaluation.get("findings") if isinstance(evaluation.get("findings"), list) else []
        findings.extend(rows[:5 - len(findings)])
    readability_value = readability_measure.get("value") if isinstance(readability_measure.get("value"), dict) else {}
    return {"available": True, "state": "current", "project_id": project_id, "chapter_id": chapter_id,
            "capture_ref": book.get("capture_ref"), "source_sha256": chapter.get("sha256"),
            "observed_at": quality.get("generated_at"),
            "writer_readability_status": readability_measure.get("status", "NOT_RUN"),
            "evaluation_status": evaluation_measure.get("status", "NOT_RUN"),
            "evaluation_detail": evaluation_measure.get("detail"),
            "chapters_available": readability_value.get("chapters_available"),
            "highest_risk": readability_value.get("highest_risk"),
            "findings": findings, "finding_evidence_state": "current_evaluations" if findings else "no_current_findings_recorded",
            "findings_truncated": len(findings) >= 5}


@tool(ToolSpec(
    name="mission_get_review_studio_proposal", version="1.0.0",
    summary="Read one durable Review Studio proposal by its exact conversation and proposal IDs.",
    input_schema={"type": "object", "properties": {
        "conversation_id": {"type": "string", "pattern": "^[A-Za-z0-9._:-]{1,128}$"},
        "proposal_id": {"type": "string", "pattern": "^[A-Za-z0-9._:-]{1,128}$"}},
        "required": ["conversation_id", "proposal_id"], "additionalProperties": False},
    requires_services=["mission"], tags=["mission", "proposal", "read-only"], timeout_s=15.0,
))
async def mission_get_review_studio_proposal(params: dict[str, Any]) -> dict[str, Any]:
    context = _context()
    conversation_id = str(params.get("conversation_id") or "")
    proposal_id = str(params.get("proposal_id") or "")
    if not _REF.fullmatch(conversation_id) or not _REF.fullmatch(proposal_id):
        raise ValueError("Invalid Workbench conversation or proposal identifier")
    raw = await asyncio.to_thread(context._get,
        f"/api/editorial-ai/proposals/{quote(conversation_id, safe='._:-')}/{quote(proposal_id, safe='._:-')}"
    )
    if not isinstance(raw, dict):
        raise ValueError("Mission returned an invalid Workbench proposal record")
    proposal = raw.get("proposal") if isinstance(raw.get("proposal"), dict) else {}
    provenance = proposal.get("provenance") if isinstance(proposal.get("provenance"), dict) else {}
    return {
        "proposal_id": proposal.get("id") or proposal_id,
        "conversation_id": conversation_id,
        "project_id": provenance.get("project_id"),
        "status": raw.get("status"),
        "writer_validation": raw.get("writer_validation"),
        "approval_recorded": bool(raw.get("approval_recorded")),
        # Workbench's durable `proposal.applied` means the operation was applied
        # historically; the current state comes from the lifecycle status (an
        # undone proposal can still retain its original application record).
        "application_recorded": bool(proposal.get("applied")),
        "currently_applied": raw.get("status") in {"applied", "accepted"},
        "operation_type": (proposal.get("operation") or {}).get("type") if isinstance(proposal.get("operation"), dict) else None,
        "undo_available": bool(proposal.get("undo_commit")),
    }
