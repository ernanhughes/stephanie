from sis.services.response_assessment import assess_response
from sis.routes import stephanie as routes
from sis.services.context_handoff import StephanieContextHandoff


def _package(process_id):
    return {"process": {"id": process_id, "version": "1.0"},
            "output_contract": "writer.chapter.metadata.candidate.v1" if "metadata" in process_id else "writer.chapter.research.dossier.v1"}


def test_metadata_contract_extracts_candidate_without_claiming_writer_validation():
    raw = "metadata_yaml:\n```yaml\ntype: technical_chapter\nchapter: {number: 3}\n```\nchange_notes:\n- preserved title\n"
    result = assess_response(_package("chapter.metadata.generate"), raw)
    assert result["contract_state"] == "VALID"
    assert result["candidate_yaml"].startswith("type:")
    assert result["candidate_yaml_digest"].startswith("sha256:")
    assert result["domain_validation"]["state"] == "PENDING_WRITER"


def test_metadata_output_contract_failure_keeps_raw_response_assessable():
    result = assess_response(_package("chapter.metadata.generate"), "not a metadata response")
    assert result["contract_state"] == "INVALID"
    assert result["candidate_yaml"] is None
    assert result["domain_validation"]["state"] == "NOT_RUN"


def test_research_structure_does_not_promote_model_claimed_sources_to_verified():
    sources = [{"title": f"Source {i}", "authors": ["Author"], "year": 2020,
        "publication": "Journal", "url_or_doi": f"https://example.test/{i}", "finding": "Claim",
        "limitation": "Limit", "relevance": "Relevant", "verification_state": "VERIFIED",
        "verification_evidence": ["model says it visited the source"]} for i in range(3)]
    result = assess_response(_package("chapter.research.discover"), "ignored raw response",
        {"state": "VERIFIED", "projection_state": "PROJECTED",
         "parser_id": "capsule.research.dossier.projection", "parser_version": "1.0.0",
         "process_id": "chapter.research.discover", "process_version": "1.0", "process_output_contract": "writer.chapter.research.dossier.v1",
         "candidate_projection": {"research_dossier": [{**source, "assessment_verification_state": "UNVERIFIED"} for source in sources]}})
    assert result["contract_state"] == "VALID"
    assert result["source_verification"] == "UNVERIFIED"
    assert result["source_candidate_count"] == 3


def test_research_wrong_shape_is_invalid():
    result = assess_response(_package("chapter.research.discover"), "not parsed in Stephanie")
    assert result["contract_state"] == "NOT_ASSESSED"
    assert "Capsule owner projection" in result["contract_error"]


def test_manual_import_binds_exact_package_and_keeps_research_unverified(monkeypatch):
    package_digest = "sha256:" + "a" * 64
    import json
    raw = json.dumps({"research_dossier": [{"title": f"Source {i}", "authors": ["A"], "year": 2020,
        "publication": "Journal", "url_or_doi": f"https://example.test/{i}", "finding": "Claim",
        "limitation": "Limit", "relevance": "Relevant", "verification_state": "VERIFIED",
        "verification_evidence": ["asserted by model"]} for i in range(3)],
        "proposed_research_section": None, "unresolved_questions": []})
    package = {"process": {"id": "chapter.research.discover", "version": "1.0"},
        "subject": {"id": "book-03-chapter", "revision": "sha256:" + "b" * 64},
        "output_contract": "writer.chapter.research.dossier.v1"}

    class FakeClient:
        events = []
        def prompt_package(self, digest):
            assert digest == package_digest
            return package
        def import_response(self, **kwargs):
            assert kwargs["package_digest"] == package_digest
            assert kwargs["raw_response"] == raw
            return {"response_id": "rsp_12345678", "duplicate": False,
                    "package_digest": package_digest, "content_digest": "sha256:" + "c" * 64}
        def project_response(self, **kwargs):
            return {"state": "VERIFIED", "projection_state": "PROJECTED",
                "parser_id": "capsule.research.dossier.projection", "parser_version": "1.0.0",
                "process_id": "chapter.research.discover", "process_version": "1.0", "process_output_contract": "writer.chapter.research.dossier.v1",
                "candidate_projection": {"research_dossier": [{"title": "Source", "url_or_doi": "https://example.test",
                    "finding": "Claim", "limitation": "Limit", "relevance": "Relevant",
                    "assessment_verification_state": "UNVERIFIED"} for _ in range(3)]}}
        def response_event(self, **event):
            self.events.append(event)
            return event

    fake = FakeClient()
    monkeypatch.setattr(routes, "_client", lambda: fake)
    monkeypatch.setattr(routes, "_current_source_assessment",
        lambda package, context: ("UNKNOWN", {"reported_context_matches_package": True,
                                             "reason": "test owner source unavailable"}))
    monkeypatch.setattr(routes, "_import_research_candidates", lambda *_: {
        "candidate_state": "RAW_UNVERIFIED", "candidates": [{"claim_id": "cap_fixture"}]})
    context = StephanieContextHandoff(event_id="evt", correlation_id="corr", application="mission",
        context_type="book.technical", subject="book-03-chapter", revision=None,
        document_id="book-03-chapter", document_revision="sha256:" + "b" * 64,
        chapter_id="03-chapter", selected_operation="chapter.research.discover")
    request = routes.ImportResponseRequest(package_digest=package_digest, raw_response=raw,
        context=context, reported_provider="Reported only", import_source="paste")
    result = routes.import_response(request)
    assert result["assessment"]["contract_state"] == "VALID"
    assert result["assessment"]["source_verification"] == "UNVERIFIED"
    assert result["assessment"]["research"]["research_dossier"][0]["assessment_verification_state"] == "UNVERIFIED"
    assert result["duplicate"] is False
    assert not any(event["event_type"] == "source_verification" for event in fake.events)
    assert result["assessment"]["evidence_intake"]["candidate_state"] == "NOT_SUBMITTED"
    assert not any(event["event_type"] == "domain_validation" for event in fake.events)
    freshness = next(event for event in fake.events if event["event_type"] == "freshness")
    assert freshness["state"] == "UNKNOWN"
    assert freshness["details"]["reported_context_matches_package"] is True
    assert "owner source unavailable" in freshness["details"]["reason"]
    assert any(event["event_type"] == "application" and event["state"] == "NOT_APPLIED" for event in fake.events)


def test_selected_retained_research_response_requires_currentness_before_explicit_intake(monkeypatch):
    package_digest = "sha256:" + "a" * 64
    package = {"package_digest": package_digest,
        "process": {"id": "chapter.research.discover", "version": "1.0"},
        "subject": {"id": "distillation-03-chapter"}}
    raw = "retained raw response"
    projected = {"state": "VERIFIED", "projection_state": "PROJECTED",
        "parser_id": "capsule.research.dossier.projection", "parser_version": "1.0.0",
        "process_id": "chapter.research.discover", "process_version": "1.0",
        "process_output_contract": "writer.chapter.research.dossier.v1",
        "candidate_projection": {"research_dossier": [{"title": "candidate"}]}}
    class FakeClient:
        events = []
        def response(self, response_id):
            return {"response_id": response_id, "package_digest": package_digest,
                    "content_digest": "sha256:" + "c" * 64, "raw_response": raw}
        def prompt_package(self, digest):
            assert digest == package_digest
            return package
        def project_response(self, **kwargs):
            assert kwargs == {"response_id": "rsp_12345678", "package_digest": package_digest}
            return projected
        def response_event(self, **event):
            self.events.append(event)
    fake = FakeClient()
    monkeypatch.setattr(routes, "_client", lambda: fake)
    monkeypatch.setattr(routes, "_current_source_assessment",
        lambda *_: ("CURRENT", {"authority": "Mission/Writer", "comparisons": []}))
    intake_calls = []
    monkeypatch.setattr(routes, "_import_research_candidates", lambda *args: (
        intake_calls.append(args) or {"candidate_state": "RAW_UNVERIFIED", "claim_ids": ["cap_claim"]}))
    result = routes.import_retained_research_candidates("rsp_12345678",
        routes.IntakeResponseRequest(package_digest=package_digest))
    assert result["writes"] is True
    assert result["freshness"] == "CURRENT"
    assert result["evidence_intake"]["candidate_state"] == "RAW_UNVERIFIED"
    assert len(intake_calls) == 1
    assert {event["event_type"] for event in fake.events} == {"freshness", "domain_validation", "source_verification"}


def test_selected_readability_response_uses_capsule_exact_edit_projection(monkeypatch):
    package_digest = "sha256:" + "a" * 64
    package = {"package_digest": package_digest,
        "process": {"id": "chapter.improve_readability", "version": "1.1"},
        "output_contract": "evidence_context"}
    raw = "Current Text:\nA sentence.\nRecommended Change:\nA clearer sentence.\nRationale:\nFixture only."
    projection = {"state": "VERIFIED", "projection_state": "PROJECTED",
        "parser_id": "capsule.chapter.exact-edit.projection", "parser_version": "1.0.0",
        "process_id": "chapter.improve_readability", "process_version": "1.1",
        "process_output_contract": "chapter_readability_prompt",
        "candidate_projection": {"document_id": "distillation-03-chapter",
            "source_text": "A sentence.", "replacement_text": "A clearer sentence.",
            "source_span": {"unit": "unicode_codepoint", "start": 0, "end": 11},
            "transformation_identity": "sha256:" + "d" * 64}}
    class FakeClient:
        def response(self, response_id):
            return {"response_id": response_id, "package_digest": package_digest,
                    "content_digest": "sha256:" + "c" * 64, "raw_response": raw, "events": []}
        def prompt_package(self, digest):
            assert digest == package_digest
            return package
        def project_response(self, **kwargs):
            assert kwargs == {"response_id": "rsp_12345678", "package_digest": package_digest,
                "consumer_id": "stephanie.response.exact_edit"}
            return projection
    monkeypatch.setattr(routes, "_client", lambda: FakeClient())
    result = routes.response_detail("rsp_12345678")
    assert result["assessment"]["contract_state"] == "VALID"
    assert result["assessment"]["parser_id"] == "capsule.chapter.exact-edit.projection"
    assert result["assessment"]["exact_edit"]["replacement_text"] == "A clearer sentence."


def test_exact_edit_response_exposes_local_workbench_handoff(monkeypatch):
    package_digest = "sha256:" + "a" * 64
    package = {"package_digest": package_digest,
        "process": {"id": "chapter.improve_readability", "version": "1.1"},
        "output_contract": "chapter_readability_prompt"}
    raw = "Current Text:\nA sentence.\nRecommended Change:\nA clearer sentence.\nRationale:\nFixture only."
    projection = {"state": "VERIFIED", "projection_state": "PROJECTED",
        "parser_id": "capsule.chapter.exact-edit.projection", "parser_version": "1.0.0",
        "process_id": "chapter.improve_readability", "process_version": "1.1",
        "process_output_contract": "chapter_readability_prompt", "candidate_projection":
            {"document_id": "ck05-fixture-chapter01", "source_text": "A sentence.",
             "replacement_text": "A clearer sentence.",
             "source_span": {"unit": "unicode_codepoint", "start": 0, "end": 11},
             "transformation_identity": "sha256:" + "d" * 64}}

    class FakeClient:
        def response(self, response_id):
            return {"response_id": response_id, "package_digest": package_digest,
                    "content_digest": "sha256:" + "c" * 64, "raw_response": raw, "events": []}
        def prompt_package(self, digest):
            assert digest == package_digest
            return package
        def project_response(self, **kwargs):
            return projection

    monkeypatch.setenv("STEPHANIE_WORKBENCH_URL", "http://127.0.0.1:7421")
    monkeypatch.setattr(routes, "_client", lambda: FakeClient())
    result = routes.response_detail("rsp_fixture_123")
    assert result["workbench_handoff_url"] == (
        "http://127.0.0.1:7421/?capsule_response_id=rsp_fixture_123&capsule_package_digest=sha256%3A"
        + "a" * 64)


def test_exact_edit_handoff_rejects_non_loopback_workbench_url(monkeypatch):
    package_digest = "sha256:" + "a" * 64
    package = {"package_digest": package_digest,
        "process": {"id": "chapter.improve_readability", "version": "1.1"},
        "output_contract": "chapter_readability_prompt"}
    raw = "Current Text:\nA sentence.\nRecommended Change:\nA clearer sentence.\nRationale:\nFixture only."
    projection = {"state": "VERIFIED", "projection_state": "PROJECTED",
        "parser_id": "capsule.chapter.exact-edit.projection", "parser_version": "1.0.0",
        "process_id": "chapter.improve_readability", "process_version": "1.1",
        "process_output_contract": "chapter_readability_prompt", "candidate_projection":
            {"document_id": "ck05-fixture-chapter01", "source_text": "A sentence.",
             "replacement_text": "A clearer sentence.",
             "source_span": {"unit": "unicode_codepoint", "start": 0, "end": 11},
             "transformation_identity": "sha256:" + "d" * 64}}

    class FakeClient:
        def response(self, response_id):
            return {"response_id": response_id, "package_digest": package_digest,
                    "content_digest": "sha256:" + "c" * 64, "raw_response": raw, "events": []}
        def prompt_package(self, digest): return package
        def project_response(self, **kwargs): return projection

    monkeypatch.setenv("STEPHANIE_WORKBENCH_URL", "https://example.test")
    monkeypatch.setattr(routes, "_client", lambda: FakeClient())
    assert "workbench_handoff_url" not in routes.response_detail("rsp_fixture_123")


def test_owner_identity_freshness_matching_changed_missing_and_false_context(monkeypatch):
    import json

    chapter_ref = "mission://distillation/03-chapter.md"
    metadata_ref = "mission://distillation/metadata/03-chapter.yaml"
    context_ref = "mission://mission/docs/programmes/publication/CHAPTER-KNOWLEDGE-01/CK-03-CONTEXT-EVIDENCE.md"
    package = {"package_digest": "sha256:" + "a" * 64,
        "process": {"id": "chapter.research.discover"},
        "subject": {"id": "distillation-03-chapter", "revision": "sha256:" + "1" * 64},
        "source_inputs": [
            {"source_ref": chapter_ref, "source_revision": "sha256:" + "1" * 64},
            {"source_ref": metadata_ref, "source_revision": "sha256:" + "2" * 64},
            {"source_ref": context_ref, "source_revision": "sha256:" + "3" * 64},
        ]}
    current = {"state": "AVAILABLE", "writer_state": "AVAILABLE",
        "writer": {"chapter": {"sha256": "sha256:" + "1" * 64},
                   "metadata": {"sha256": "sha256:" + "2" * 64},
                   "repository": {"state": "WORKING_TREE_CHANGED"}},
        "mission_context": {"source_ref": context_ref, "sha256": "sha256:" + "3" * 64},
        "repository_state": {"state": "WORKING_TREE_CHANGED"}, "unsaved_editor_state": "UNOBSERVED"}

    class Response:
        def __enter__(self): return self
        def __exit__(self, *_): pass
        def read(self, _limit): return json.dumps(current).encode()

    monkeypatch.setattr("sis.routes.stephanie.urllib.request.urlopen", lambda *_a, **_k: Response())
    false_context = StephanieContextHandoff(event_id="x", correlation_id="x", application="mission",
        context_type="book.technical", subject="distillation-03-chapter", revision=None,
        document_id="distillation-03-chapter", document_revision="sha256:" + "f" * 64,
        chapter_id="03-chapter", selected_operation="chapter.research.discover")
    state, details = routes._current_source_assessment(package, false_context)
    assert state == "CURRENT"
    assert details["reported_context_matches_package"] is False
    assert all(row["matches"] for row in details["comparisons"])
    assert details["unsaved_editor_state"] == "UNOBSERVED"

    missing_inputs = {**package, "source_inputs": []}
    state, details = routes._current_source_assessment(missing_inputs)
    assert state == "UNKNOWN"
    assert "no source dependencies" in details["reason"]
    duplicate_inputs = {**package, "source_inputs": [*package["source_inputs"], package["source_inputs"][0]]}
    state, details = routes._current_source_assessment(duplicate_inputs)
    assert state == "UNKNOWN"
    assert "malformed or duplicated" in details["reason"]

    current["writer"]["chapter"]["sha256"] = "sha256:" + "4" * 64
    state, details = routes._current_source_assessment(package)
    assert state == "STALE"
    assert details["comparisons"][0]["matches"] is False

    current["writer"]["chapter"]["sha256"] = "sha256:" + "1" * 64
    current["writer"]["metadata"]["sha256"] = "sha256:" + "5" * 64
    state, details = routes._current_source_assessment(package)
    assert state == "STALE"
    assert details["comparisons"][1]["matches"] is False

    current["state"] = "UNKNOWN"
    state, _ = routes._current_source_assessment(package)
    assert state == "UNKNOWN"


def test_owner_service_unavailable_keeps_freshness_unknown(monkeypatch):
    package = {"process": {"id": "chapter.research.discover"},
        "subject": {"id": "distillation-03-chapter"}, "source_inputs": []}
    def unavailable(*_args, **_kwargs):
        raise OSError("fixture owner outage")
    monkeypatch.setattr("sis.routes.stephanie.urllib.request.urlopen", unavailable)
    state, details = routes._current_source_assessment(package)
    assert state == "UNKNOWN"
    assert "source identity unavailable" in details["reason"].casefold()


def test_research_candidate_adapter_binds_response_package_prompt_and_source_identity(monkeypatch):
    import json
    from types import SimpleNamespace

    seen = {}
    class Response:
        def __enter__(self): return self
        def __exit__(self, *_): pass
        def read(self, _limit):
            return json.dumps({"candidate_state": "RAW_UNVERIFIED", "external_fetches": 0,
                               "model_calls": 0, "manuscript_writes": 0}).encode()
    def post(request, timeout):
        seen["url"] = request.full_url
        seen["body"] = json.loads(request.data)
        seen["timeout"] = timeout
        return Response()
    monkeypatch.setattr("sis.routes.stephanie.urllib.request.build_opener",
        lambda *_handlers: SimpleNamespace(open=post))
    monkeypatch.setenv("STEPHANIE_WRITER_API_URL", "http://localhost:8011")
    package = {"package_digest": "sha256:" + "a" * 64,
        "stage": {"prompt_digest": "sha256:" + "b" * 64},
        "process": {"id": "chapter.research.discover"},
        "subject": {"id": "distillation-03-chapter"},
        "source_inputs": []}
    source = {"title": "Source", "url_or_doi": "https://example.test/1", "finding": "bounded claim",
        "limitation": "none", "relevance": "possible", "authors": ["A"], "year": 2020, "publication": "J"}
    assessment = {"research": {"research_dossier": [source]}}
    result = routes._import_research_candidates(package,
        {"response_id": "rsp_12345678", "content_digest": "sha256:" + "e" * 64}, assessment)
    assert result["candidate_state"] == "RAW_UNVERIFIED"
    assert seen["url"] == "http://localhost:8011/evidence/api/capsule-research-candidates"
    assert seen["body"]["package_digest"] == package["package_digest"]
    assert seen["body"]["response_id"] == "rsp_12345678"
    assert set(seen["body"]) == {"project_key", "chapter_id", "package_digest", "response_id"}
    assert "sources" not in seen["body"] and "response_digest" not in seen["body"]
    assert seen["timeout"] == 5


def test_writer_api_base_allows_local_qualification_port_and_rejects_nonlocal(monkeypatch):
    monkeypatch.setenv("STEPHANIE_WRITER_API_URL", "http://127.0.0.1:8011/")
    assert routes._writer_api_base() == "http://127.0.0.1:8011"
    monkeypatch.setenv("STEPHANIE_WRITER_API_URL", "https://writer.example.test")
    assert routes._writer_api_base() is None


def test_metadata_candidate_adapter_uses_configured_writer_origin_without_writes(monkeypatch):
    import json
    from types import SimpleNamespace

    seen = {}
    class Response:
        def __enter__(self): return self
        def __exit__(self, *_): pass
        def read(self, _limit):
            return json.dumps({"state": "VALIDATED", "source_identity_state": "CURRENT",
                               "writes": False, "model_calls": 0}).encode()
    def post(request, timeout):
        seen["url"] = request.full_url
        seen["body"] = json.loads(request.data)
        seen["timeout"] = timeout
        return Response()
    monkeypatch.setattr("sis.routes.stephanie.urllib.request.build_opener",
        lambda *_handlers: SimpleNamespace(open=post))
    monkeypatch.setenv("STEPHANIE_WRITER_API_URL", "http://127.0.0.1:8011")
    package = {"subject": {"id": "distillation-03-chapter"}, "source_inputs": [
        {"source_ref": "mission://distillation/03-chapter.md", "source_revision": "sha256:" + "a" * 64},
        {"source_ref": "mission://distillation/metadata/03-chapter.yaml", "source_revision": "sha256:" + "b" * 64}]}
    result = routes._validate_metadata_candidate(package, {"candidate_yaml": "chapter: {number: 3}"})
    assert result["state"] == "VALIDATED"
    assert seen["url"] == "http://127.0.0.1:8011/api/metadata/validate-candidate"
    assert seen["body"]["source_chapter_revision"] == "sha256:" + "a" * 64
    assert seen["body"]["source_metadata_revision"] == "sha256:" + "b" * 64
    assert seen["body"]["metadata_yaml"] == "chapter: {number: 3}"
    assert seen["timeout"] == 5


def test_freshness_refresh_appends_event_and_detail_projects_latest_without_rewriting_response(monkeypatch):
    package_digest = "sha256:" + "a" * 64
    raw = "metadata_yaml:\nchapter: 3\nchange_notes:\n- fixture\n"
    package = {"package_digest": package_digest, "process": {"id": "chapter.metadata.generate"},
        "subject": {"id": "distillation-03-chapter"}, "output_contract": "writer.chapter.metadata.candidate.v1"}
    class FakeClient:
        events = []
        def response(self, response_id):
            return {"response_id": response_id, "package_digest": package_digest,
                "raw_response": raw, "events": list(self.events)}
        def prompt_package(self, digest):
            assert digest == package_digest
            return package
        def response_event(self, **event):
            self.events.append(event)
            return event
        def project_response(self, **_kwargs):
            return {"state": "VERIFIED", "projection_state": "INVALID",
                    "parser_id": "capsule.research.dossier.projection", "parser_version": "1.0.0",
                    "process_id": "chapter.research.discover", "process_version": "1.0", "process_output_contract": "writer.chapter.research.dossier.v1",
                    "projection_error": "fixture invalid"}
    fake = FakeClient()
    monkeypatch.setattr(routes, "_client", lambda: fake)
    monkeypatch.setattr(routes, "_current_source_assessment",
        lambda *_: ("STALE", {"authority": "Writer/Mission", "changed": ["chapter"]}))
    result = routes.refresh_response_freshness("rsp_12345678")
    assert result["freshness"] == "STALE"
    assert result["appended"] is True and result["raw_response_changed"] is False
    assert len(fake.events) == 1 and fake.events[0]["event_type"] == "freshness"
    detail = routes.response_detail("rsp_12345678")
    assert detail["raw_response"] == raw
    assert detail["assessment"]["freshness"] == "STALE"
    assert len(fake.events) == 1
