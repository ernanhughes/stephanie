import asyncio
import hashlib
import json
from types import SimpleNamespace

import pytest

from stephanie.tools import mission_books
from stephanie.tools.protocol import registered_tools


REGISTRY = {
    "books": [{
        "project_id": "ar04a-r2-isolated-distillation",
        "title": "AR-04A-R2 isolated Distillation copy",
        "available": True,
        "chapter_count": 1,
        "profile": "technical",
        "publication_status": "registered",
        "chapter_dir": "C:/private/path/must-not-be-returned",
    }],
}
BOOK = {
    "id": "alive-book-1",
    "ready": True,
    "source": {"capture_ref": "capture-1", "status": "current"},
    "chapters": [{"chapter_id": "06-chapter.md", "title": "Chapter Six", "order": 6,
                  "word_count": 120, "sha256": "a" * 64, "status": "current"}],
}
_CHAPTER_TEXT = "# Chapter Six\n\nCurrent text."
CHAPTER = {"title": "Chapter Six", "sha256": "a" * 64,
           "markdown_sha256": hashlib.sha256(_CHAPTER_TEXT.encode()).hexdigest(),
           "markdown": _CHAPTER_TEXT}


def test_tools_are_registered_read_only_and_list_registered_books(monkeypatch):
    calls = []

    def get(url, *, params=None, timeout=None):
        calls.append(url)
        return SimpleNamespace(raise_for_status=lambda: None, json=lambda: REGISTRY)

    monkeypatch.setattr("sis.services.mission_project_context.httpx.get", get)
    tool = next(item for item in registered_tools() if item.name == "mission_list_registered_books")
    result = asyncio.run(tool.handler({}))

    assert result["count"] == 1
    assert result["books"][0]["project_id"] == "ar04a-r2-isolated-distillation"
    assert "chapter_dir" not in json.dumps(result)
    assert calls == ["http://127.0.0.1:8790/api/books/writer-registry"]
    assert not {item.name for item in registered_tools()} & {
        "mission_approve_proposal", "mission_apply_proposal", "mission_undo_proposal"
    }
    assert {"mission_generate_review_studio_alternatives", "mission_critique_review_studio_candidate",
            "mission_retain_pending_review_studio_proposal"} <= {item.name for item in registered_tools()}


def test_editorial_binding_reloads_current_source_and_derives_exact_selection(monkeypatch):
    markdown = "# Chapter Six\n\nA source-bound selected paragraph.\n\nOther text."
    context = SimpleNamespace(base_url="http://127.0.0.1:8790", _get=lambda path: (
        {"state": "ready", "book": {"source": {"capture_ref": "capture-1", "mode": "live", "status": "current"}}}
        if path.endswith("/ar04a-r2-isolated-distillation") else
        {"markdown": markdown, "sha256": "a" * 64}
    ))
    monkeypatch.setattr(mission_books, "_context", lambda: context)
    start = markdown.index("A source-bound")
    ctx, binding = mission_books._editorial_binding({"project_id": "ar04a-r2-isolated-distillation",
        "chapter_id": "06-chapter.md", "start": start, "end": start + len("A source-bound selected paragraph.")})
    assert ctx is context
    assert binding["selected_text"] == "A source-bound selected paragraph."
    assert binding["source_mode"] == "live"
    assert len(binding["selected_sha256"]) == 64


def test_registered_book_listing_is_compact_enough_for_worker_continuation(monkeypatch):
    many_books = {"books": [
        {"project_id": f"book-{index:02d}-with-a-long-project-identifier", "title": f"Book title {index}",
         "available": True, "chapter_count": 12, "profile": "technical", "publication_status": "draft"}
        for index in range(34)
    ]}
    monkeypatch.setattr("sis.services.mission_project_context.httpx.get", lambda *a, **k:
        SimpleNamespace(raise_for_status=lambda: None, json=lambda: many_books))
    tool = next(item for item in registered_tools() if item.name == "mission_list_registered_books")
    result = asyncio.run(tool.handler({}))
    assert result["count"] == 34
    assert len(json.dumps(result, separators=(",", ":"))) < 3200
    assert set(result["books"][0]) == {"project_id", "title"}


def test_chapter_listing_compacts_large_books_without_losing_chapter_identity(monkeypatch):
    chapters = [{"chapter_id": f"{i:02d}-chapter.md", "title": f"Chapter {i} " + "x" * 80,
                 "status": "current", "sha256": "a" * 64, "word_count": 1000}
                for i in range(1, 44)]
    book = {"registered": {"project_id": "distillation"}, "book_id": "book-1",
            "capture_ref": "capture-1", "source_status": "current", "ready": True,
            "chapters": chapters}
    monkeypatch.setattr(mission_books, "_context", lambda: object())
    monkeypatch.setattr(mission_books, "_book", lambda _ctx, project_id: book)
    tool = next(item for item in registered_tools() if item.name == "mission_list_book_chapters")

    result = asyncio.run(tool.handler({"project_id": "distillation"}))

    assert result["chapter_count"] == 43
    assert result["chapters"][5]["chapter_id"] == "06-chapter.md"
    assert len(json.dumps(result, separators=(",", ":"))) < 7000
    assert "sha256" not in result["chapters"][5]


def test_editorial_tool_result_compaction_preserves_decision_and_receipt_fields():
    raw = {
        "task_id": "crit-1", "status": "critique_only_no_acceptance",
        "source": {"sha256": "a" * 64, "capture_ref": "capture-1", "source_mode": "live", "path": "private"},
        "worker_request_id": "wrq_1234567890abcdef1234567890abcdef",
        "candidate_sha256": "b" * 64,
        "critic": {"execution_id": "exec-1", "status": "SUCCEEDED",
                   "requested": {"route": "default_luna_go", "model": "opencode-go/gpt-6-luna"},
                   "observed": {"provider": "opencode-go", "model": "gpt-6-luna"},
                   "provider_events": [{"detail": "x" * 10000}],
                   "cost": {"low_usd": 0.001, "high_usd": 0.002, "currency": "USD", "status": "known"}},
        "critique": {"issues": [], "meaning_preserved": True,
                     "protected_content_preserved": True, "clarity": 4, "technical_accuracy": 5,
                     "reader_comprehension": 4, "authorial_voice": 3, "formatting": 4,
                     "genuinely_preferable": True, "recommendation": "accept"},
        "budget": {"cap_usd": 5.0, "estimated_usd": 0.02, "reserved_usd": 0.0,
                   "calls": [{"detail": "x" * 10000}]},
    }

    compact = mission_books._compact_editorial_result("critique", raw)

    assert compact["worker_request_id"] == raw["worker_request_id"]
    assert compact["candidate_sha256"] == "b" * 64
    assert compact["critique"]["recommendation"] == "accept"
    assert compact["critique"]["clarity"] == 4
    assert compact["critique"]["genuinely_preferable"] is True
    assert compact["worker"]["observed"]["model"] == "gpt-6-luna"
    assert compact["budget"] == {"cap_usd": 5.0, "estimated_usd": 0.02, "reserved_usd": 0.0}
    assert len(json.dumps(compact, separators=(",", ":"))) < 2000


def test_pending_proposal_tool_preserves_exact_candidate_and_compacts_receipt(monkeypatch):
    seen = {}
    monkeypatch.setattr(mission_books, "_editorial_binding", lambda _params: (
        SimpleNamespace(), {"project_id": "book-a", "chapter_id": "chapter-1", "start": 10,
                            "end": 20, "capture_ref": "capture-1", "source_mode": "live",
                            "source_sha256": "a" * 64, "selected_text": "original",
                            "selected_sha256": "b" * 64}
    ))
    def post(_context, path, payload, *, headers=None):
        seen.update(path=path, payload=payload, headers=headers)
        return {"status": "proposal_retained", "source": {"sha256": "a" * 64, "capture_ref": "capture-1"},
                "generation": {"worker_request_id": "wrq_gen", "model": "deepseek", "candidate_sha256": "c" * 64},
                "critique": {"worker_request_id": "wrq_crit", "model": "luna", "candidate_sha256": "c" * 64},
                "workbench": {"conversation_id": "conv-1", "proposal": {"id": "proposal-1", "status": "pending",
                                                                               "path": "book/chapter.md", "large": "x" * 10000}},
                "budget": {"cap_usd": 5.0, "estimated_usd": 0.1, "reserved_usd": 0.0,
                           "calls": [{"large": "x" * 10000}]}}
    monkeypatch.setattr(mission_books, "_post_mission", post)
    result = asyncio.run(mission_books.mission_retain_pending_review_studio_proposal({
        "project_id": "book-a", "chapter_id": "chapter-1", "start": 10, "end": 20,
        "idempotency_key": "proposal-key-123", "instruction": "Clarify the passage",
        "replacement": "  exact candidate  ", "generation_worker_request_id": "wrq_gen",
        "generation_candidate_sha256": "c" * 64, "critique_worker_request_id": "wrq_crit",
        "critique_candidate_sha256": "c" * 64,
    }))

    assert seen["path"] == "/api/editorial-ai/service/proposals"
    assert seen["payload"]["replacement"] == "exact candidate"
    assert seen["headers"] == {"X-Mission-Service-Caller": "stephanie"}
    assert result["workbench"]["proposal"]["status"] == "pending"
    assert result["review_studio_url"].endswith("proposal_id=proposal-1")
    assert len(json.dumps(result, separators=(",", ":"))) < 2000


def test_current_chapter_read_is_bound_to_registered_id_and_capture(monkeypatch):
    calls = []
    payloads = {
        "/api/books/writer-registry": REGISTRY,
        "/api/living-book/projects/ar04a-r2-isolated-distillation/book": BOOK,
        "/api/living-book/projects/ar04a-r2-isolated-distillation/chapters/06-chapter.md": CHAPTER,
    }

    def get(url, *, params=None, timeout=None):
        path = url.removeprefix("http://127.0.0.1:8790")
        calls.append(path)
        return SimpleNamespace(raise_for_status=lambda: None, json=lambda: payloads[path])

    monkeypatch.setattr("sis.services.mission_project_context.httpx.get", get)
    tool = next(item for item in registered_tools() if item.name == "mission_read_current_chapter")
    result = asyncio.run(tool.handler({"project_id": "ar04a-r2-isolated-distillation", "chapter_id": "06-chapter.md"}))

    assert result["available"] is True
    assert result["capture_ref"] == "capture-1"
    assert result["source_sha256"] == "a" * 64
    assert "markdown" not in result
    assert result["character_count"] == len(CHAPTER["markdown"])
    assert calls[-1].endswith("/book")  # capture is rechecked after the chapter read


@pytest.mark.parametrize("project_id,chapter_id", [
    ("../../outside", "06-chapter.md"),
    ("ar04a-r2-isolated-distillation", "..\\secret.md"),
])
def test_read_rejects_unknown_roots_and_unregistered_chapters(monkeypatch, project_id, chapter_id):
    calls = []

    def get(url, *, params=None, timeout=None):
        calls.append(url)
        path = url.removeprefix("http://127.0.0.1:8790")
        payload = REGISTRY if path == "/api/books/writer-registry" else BOOK
        return SimpleNamespace(raise_for_status=lambda: None, json=lambda: payload)

    monkeypatch.setattr("sis.services.mission_project_context.httpx.get", get)
    tool = next(item for item in registered_tools() if item.name == "mission_read_current_chapter")
    with pytest.raises(ValueError):
        asyncio.run(tool.handler({"project_id": project_id, "chapter_id": chapter_id}))
    assert all("outside" not in url and "secret" not in url for url in calls)


def test_review_studio_tool_reads_exact_proposal_without_mutation(monkeypatch):
    calls = []
    payload = {"proposal": {"id": "rs-1", "applied": False,
                            "provenance": {"project_id": "ar04a-r2-isolated-distillation"}},
               "status": "accepted", "writer_validation": {"candidate_delta_gate": "PASS"},
               "approval_recorded": True}

    def get(url, *, params=None, timeout=None):
        calls.append(url)
        return SimpleNamespace(raise_for_status=lambda: None, json=lambda: payload)

    monkeypatch.setattr("sis.services.mission_project_context.httpx.get", get)
    tool = next(item for item in registered_tools() if item.name == "mission_get_review_studio_proposal")
    result = asyncio.run(tool.handler({"conversation_id": "conv-1", "proposal_id": "rs-1"}))

    assert result["proposal_id"] == "rs-1" and result["project_id"] == "ar04a-r2-isolated-distillation"
    assert result["application_recorded"] is False
    assert result["currently_applied"] is True and calls[0].endswith("/conv-1/rs-1")
    assert not any("/apply" in call or "/undo" in call or "/approval" in call for call in calls)


def test_undone_proposal_distinguishes_historical_application_from_current_state(monkeypatch):
    payload = {"proposal": {"id": "rs-1", "applied": True,
                            "provenance": {"project_id": "ar04a-r2-isolated-distillation"}},
               "status": "undone", "approval_recorded": True}

    def get(url, *, params=None, timeout=None):
        return SimpleNamespace(raise_for_status=lambda: None, json=lambda: payload)

    monkeypatch.setattr("sis.services.mission_project_context.httpx.get", get)
    result = asyncio.run(mission_books.mission_get_review_studio_proposal(
        {"conversation_id": "conv-1", "proposal_id": "rs-1"}))

    assert result["application_recorded"] is True
    assert result["currently_applied"] is False


def test_search_returns_bounded_source_bound_passage(monkeypatch):
    calls = []
    markdown = "# Chapter Six\n\n" + ("A short unrelated introduction.\n\n" * 80) + "The key theme is reliable evidence and careful inference."
    chapter = {**CHAPTER, "markdown": markdown, "markdown_sha256": hashlib.sha256(markdown.encode()).hexdigest()}
    payloads = {
        "/api/books/writer-registry": REGISTRY,
        "/api/living-book/projects/ar04a-r2-isolated-distillation/book": BOOK,
        "/api/living-book/projects/ar04a-r2-isolated-distillation/chapters/06-chapter.md": chapter,
    }
    def get(url, *, params=None, timeout=None):
        path = url.removeprefix("http://127.0.0.1:8790")
        calls.append(path)
        return SimpleNamespace(raise_for_status=lambda: None, json=lambda: payloads[path])
    monkeypatch.setattr("sis.services.mission_project_context.httpx.get", get)
    tool = next(item for item in registered_tools() if item.name == "mission_search_current_chapter")
    result = asyncio.run(tool.handler({"project_id": "ar04a-r2-isolated-distillation", "chapter_id": "06-chapter.md", "query": "reliable evidence"}))
    assert result["available"] is True
    assert result["capture_ref"] == "capture-1"
    assert result["returned_characters"] <= 4000
    assert "reliable evidence" in result["passages"][0]["text"]
    for passage in result["passages"]:
        assert markdown[passage["start_char"]:passage["end_char"]] == passage["text"]


def test_read_rejects_chapter_digest_change_under_same_capture(monkeypatch):
    calls = []
    changed_book = {**BOOK, "chapters": [{**BOOK["chapters"][0], "sha256": "c" * 64}]}
    payloads = {
        "/api/books/writer-registry": [REGISTRY, REGISTRY],
        "/api/living-book/projects/ar04a-r2-isolated-distillation/book": [BOOK, changed_book],
        "/api/living-book/projects/ar04a-r2-isolated-distillation/chapters/06-chapter.md": CHAPTER,
    }
    def get(url, *, params=None, timeout=None):
        path = url.removeprefix("http://127.0.0.1:8790")
        calls.append(path)
        value = payloads[path]
        if isinstance(value, list):
            value = value.pop(0)
        return SimpleNamespace(raise_for_status=lambda: None, json=lambda: value)
    monkeypatch.setattr("sis.services.mission_project_context.httpx.get", get)
    tool = next(item for item in registered_tools() if item.name == "mission_read_current_chapter")
    result = asyncio.run(tool.handler({"project_id": "ar04a-r2-isolated-distillation", "chapter_id": "06-chapter.md"}))
    assert result["available"] is False
    assert result["state"] == "source_changed_during_read"


def test_tool_registry_rejects_invalid_schema_before_handler(monkeypatch):
    from stephanie.services.tool_registry_service import ToolRegistryService
    registry = ToolRegistryService(packages=[], service_facts={"mission": {"is_healthy": True}})
    registry.initialize()
    async def forbidden(_params):
        raise AssertionError("invalid request must not reach the handler")
    monkeypatch.setattr(mission_books, "_books", forbidden)
    result = asyncio.run(registry.call("mission_list_book_chapters", {"project_id": "../secret", "extra": True}))
    assert result["error"] == "Invalid tool parameters"
