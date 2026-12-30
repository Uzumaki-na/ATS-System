"""Offline regression tests for Phase 3 evidence, offsets, API contract, and diagnostics."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

import api.main as api
from data.pdf_processing import PDFProcessingConfig, PDFTextExtractor
from models.skill_trie import SkillTrie
from pipeline.evidence import (
    build_candidate_evidence,
    build_jd_evidence,
    redact_contacts,
)
from pipeline.inference import CandidateResult
from pipeline.scoring import JobFeatures, ScoringPolicy


def _make_two_page_pdf(page1_text: str, page2_text: str) -> bytes:
    """Build a minimal valid 2-page PDF with Helvetica text streams (no extra deps)."""
    def _esc(s: str) -> str:
        return s.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")

    s1 = f"BT /F1 12 Tf 72 720 Td ({_esc(page1_text)}) Tj ET".encode("latin-1")
    s2 = f"BT /F1 12 Tf 72 720 Td ({_esc(page2_text)}) Tj ET".encode("latin-1")

    objects = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R 4 0 R] /Count 2 >>\nendobj\n",
        b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 5 0 R >> >> /Contents 6 0 R >>\nendobj\n",
        b"4 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 5 0 R >> >> /Contents 7 0 R >>\nendobj\n",
        b"5 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
        f"6 0 obj\n<< /Length {len(s1)} >>\nstream\n".encode("ascii") + s1 + b"\nendstream\nendobj\n",
        f"7 0 obj\n<< /Length {len(s2)} >>\nstream\n".encode("ascii") + s2 + b"\nendstream\nendobj\n",
    ]
    buf = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for obj in objects:
        offsets.append(len(buf))
        buf.extend(obj)
    xref_pos = len(buf)
    buf.extend(f"xref\n0 {len(objects) + 1}\n".encode("ascii"))
    buf.extend(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        buf.extend(f"{off:010d} 00000 n \n".encode("ascii"))
    buf.extend(
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("ascii")
    )
    return bytes(buf)


def _skill_trie_fixture(tmp_path: Path) -> SkillTrie:
    db = tmp_path / "skill_db.json"
    db.write_text(
        """
        {
          "skills": [
            {"name": "Python", "category": "programming_language", "aliases": ["python", "py"]},
            {"name": "Kubernetes", "category": "devops", "aliases": ["kubernetes", "k8s"]},
            {"name": "PostgreSQL", "category": "database", "aliases": ["postgresql", "postgres"]},
            {"name": "Docker", "category": "devops", "aliases": ["docker"]}
          ]
        }
        """,
        encoding="utf-8",
    )
    return SkillTrie(str(db))


def test_redact_contacts_hides_pii_and_preserves_year_ranges_and_unicode():
    raw = (
        "Résumé — Café Engineer\n"
        "Email: jane.doe@example.com | Phone: +1 (212) 555-0199\n"
        "LinkedIn: https://linkedin.com/in/janedoe\n"
        "Experience: 2018 - 2022 and 2022 – 2025."
    )
    clean, redacted = redact_contacts(raw)
    assert redacted is True
    assert "jane.doe@example.com" not in clean
    assert "555-0199" not in clean
    assert "linkedin.com/in/janedoe" not in clean
    assert "2018 - 2022" in clean
    assert "2022 – 2025" in clean
    assert "Résumé — Café" in clean


def test_skill_trie_match_with_spans_handles_unicode_expansion_and_aliases(tmp_path):
    trie = _skill_trie_fixture(tmp_path)
    # Turkish 'İ' expands from 1 char to 2 chars under .lower() — offsets MUST still match original text.
    text = "İstanbul 🚀 team built services with K8s and Python; also Postgres."
    spans = trie.match_with_spans(text)
    by_skill = {s["skill"]: s for s in spans}
    assert set(by_skill) == {"Kubernetes", "Python", "PostgreSQL"}
    for s in spans:
        assert text[s["start"]:s["end"]] == s["match"]
    assert by_skill["Kubernetes"]["match"] == "K8s"
    assert by_skill["PostgreSQL"]["match"] == "Postgres"
    assert "k8s" in trie.get_aliases("Kubernetes")
    assert "postgres" in trie.get_aliases("PostgreSQL")


def test_jd_evidence_priorities_offsets_aliases_and_no_invented_items(tmp_path):
    trie = _skill_trie_fixture(tmp_path)
    stub_extractor = SimpleNamespace(
        extract_skill_spans=trie.match_with_spans,
        get_skill_aliases=trie.get_aliases,
    )
    jd = (
        "Senior Backend Engineer\n"
        "Contact hiring@acme.example for questions.\n"
        "Overview:\n"
        "Build reliable systems with PostgreSQL.\n"
        "Requirements:\n"
        "- 5+ years of experience in backend engineering\n"
        "- Strong Python skills (required)\n"
        "Nice to Have:\n"
        "- Familiarity with k8s\n"
        "Education:\n"
        "- B.S. in Computer Science\n"
    )
    ev = build_jd_evidence(jd, ["Python", "Kubernetes", "PostgreSQL"], extractor=stub_extractor, scoring_mode="weighted")
    assert ev["redacted"] is True
    assert "hiring@acme.example" not in ev["source_text"]
    assert ev["encoding"] == "unicode_codepoints"

    reqs = {r["label"]: r for r in ev["requirements"]}
    assert reqs["Python"]["priority"] == "required"
    assert reqs["Python"]["priority_basis"] in ("section_header", "inline_cue")
    assert reqs["Python"]["scoring_linked"] is True
    assert reqs["Python"]["scoring_signals"] == ["skill_overlap"]

    assert reqs["Kubernetes"]["priority"] == "preferred"
    assert reqs["Kubernetes"]["exact_text"] == "k8s"
    assert "k8s" in reqs["Kubernetes"]["aliases"]

    assert reqs["PostgreSQL"]["priority"] == "unspecified"
    assert reqs["PostgreSQL"]["priority_basis"] == "none"

    assert "5+ years experience" in reqs
    assert reqs["5+ years experience"]["scoring_linked"] is False

    assert "Bachelor's degree" in reqs
    assert reqs["Bachelor's degree"]["scoring_linked"] is False

    # Every offset must slice exact wording from source_text and snippet.
    for r in ev["requirements"]:
        assert ev["source_text"][r["start"]:r["end"]] == r["exact_text"]
        assert r["snippet"][r["snippet_start"]:r["snippet_end"]] == r["exact_text"]


def test_jd_evidence_legacy_mode_marks_skills_not_scoring_linked(tmp_path):
    trie = _skill_trie_fixture(tmp_path)
    stub_extractor = SimpleNamespace(
        extract_skill_spans=trie.match_with_spans,
        get_skill_aliases=trie.get_aliases,
    )
    ev = build_jd_evidence("Need Python", ["Python"], extractor=stub_extractor, scoring_mode="legacy")
    assert ev["requirements"][0]["scoring_linked"] is False
    assert ev["requirements"][0]["scoring_signals"] == []


def test_candidate_evidence_distinguishes_demonstrated_mentioned_negated_unknown_and_pages(tmp_path):
    trie = _skill_trie_fixture(tmp_path)
    stub_extractor = SimpleNamespace(
        extract_skill_spans=trie.match_with_spans,
        get_skill_aliases=trie.get_aliases,
    )
    jd = (
        "Requirements:\n"
        "- Python\n"
        "- Kubernetes\n"
        "- Docker\n"
        "- PostgreSQL\n"
        "- 4+ years of experience\n"
        "Education:\n"
        "- Master's degree\n"
    )
    jd_ev = build_jd_evidence(
        jd, ["Python", "Kubernetes", "Docker", "PostgreSQL"], extractor=stub_extractor, scoring_mode="coverage"
    )

    page1 = (
        "Jane Candidate | email: secret@domain.org | phone: 415-555-0123\n"
        "Built and deployed production APIs using Python for 6 years.\n"
        "Skills: Docker\n"
    )
    page2 = (
        "Have no experience with k8s or container orchestration.\n"
        "Completed B.S. in Math.\n"
    )
    full_text = f"{page1}\n{page2}"
    features = JobFeatures(jd, ["Python", "Kubernetes", "Docker", "PostgreSQL"]).compare(
        full_text, ["Python", "Kubernetes", "Docker"]
    )
    breakdown = ScoringPolicy.from_config({}).explain(features, 1.0, 0.72, "coverage")

    ev = build_candidate_evidence(
        resume_text=full_text,
        jd_evidence=jd_ev,
        extractor=stub_extractor,
        score_breakdown=breakdown,
        category_predicted="ENGINEERING",
        category_target="ENGINEERING",
        category_confidence=0.91,
        category_factor=1.0,
        matched_job_skills=features.matched_skills,
        pages=[{"page": 1, "text": page1}, {"page": 2, "text": page2}],
        experience_years=6,
    )

    assert ev["redacted"] is True
    assert ev["page_numbers_available"] is True
    assert ev["page_count"] == 2
    by_label = {r["label"]: r for r in ev["requirements"]}

    assert by_label["Python"]["status"] == "demonstrated"
    assert by_label["Python"]["match_type"] == "exact"
    assert by_label["Python"]["excerpts"][0]["page"] == 1
    assert "secret@domain.org" not in by_label["Python"]["excerpts"][0]["snippet"]
    assert "555-0123" not in by_label["Python"]["excerpts"][0]["snippet"]

    assert by_label["Docker"]["status"] == "mentioned"
    assert by_label["Docker"]["excerpts"][0]["page"] == 1

    assert by_label["Kubernetes"]["status"] == "negated"
    assert by_label["Kubernetes"]["match_type"] == "alias"
    assert by_label["Kubernetes"]["matched_surface"] == "k8s"
    assert by_label["Kubernetes"]["excerpts"][0]["page"] == 2
    assert by_label["Kubernetes"]["score_caveat"] is not None

    assert by_label["PostgreSQL"]["status"] == "unknown"
    assert by_label["PostgreSQL"]["match_type"] == "none"
    assert by_label["PostgreSQL"]["excerpts"] == []

    assert by_label["4+ years experience"]["status"] == "demonstrated"
    assert by_label["4+ years experience"]["scoring_linked"] is False

    assert by_label["Master's degree"]["status"] == "unknown"
    assert by_label["Master's degree"]["scoring_linked"] is False

    # Excerpt offsets must slice exact match_text.
    for r in ev["requirements"]:
        for ex in r["excerpts"]:
            assert ex["snippet"][ex["snippet_start"]:ex["snippet_end"]] == ex["match_text"]

    # Component links reflect exact real signals without inventing neural attribution.
    link_map = {c["signal"]: c for c in ev["component_links"]}
    assert set(link_map) == {"skill_coverage", "keyword_overlap", "category", "cross_encoder"}
    assert link_map["cross_encoder"]["linked_requirement_ids"] == []
    assert link_map["category"]["linked_requirement_ids"] == []
    assert "not produced" in link_map["cross_encoder"]["evidence_summary"].lower()


def test_pdf_extractor_extract_pages_stream_preserves_page_numbers():
    pdf_bytes = _make_two_page_pdf(
        "Page One Python Engineer built scalable backend APIs",
        "Page Two Kubernetes deployment and PostgreSQL databases",
    )
    extractor = PDFTextExtractor(PDFProcessingConfig(cache_enabled=False))
    stream = BytesIO(pdf_bytes)
    pages = extractor.extract_pages_stream(stream)
    assert not stream.closed
    assert not extractor.cache
    assert [p["page"] for p in pages] == [1, 2]
    assert "Python" in pages[0]["text"]
    assert "Kubernetes" in pages[1]["text"]


def test_api_phase3_evidence_preserves_scores_handles_duplicates_and_diagnostics(monkeypatch, tmp_path):
    trie = _skill_trie_fixture(tmp_path)

    class StubExtractor:
        gliner_status = "disabled"
        extract_skill_spans = staticmethod(trie.match_with_spans)
        get_skill_aliases = staticmethod(trie.get_aliases)
        extract_skills_list = staticmethod(lambda text: sorted({m["skill"] for m in trie.match(text)}))

    class StubEngine:
        retrieval_k = 100
        scoring_mode = "weighted"
        _models_trained = True
        extractor = StubExtractor()

        def rank_candidates(self, job_description, job_category, candidates, top_k):
            jd_skills = self.extractor.extract_skills_list(job_description)
            jf = JobFeatures(job_description, jd_skills)
            policy = ScoringPolicy.from_config({})
            out = []
            for c in candidates:
                res_skills = self.extractor.extract_skills_list(c["text"])
                feat = jf.compare(c["text"], res_skills)
                bd = policy.explain(feat, 1.0, 0.5, self.scoring_mode)
                out.append(CandidateResult(
                    candidate_id=c["id"],
                    final_score=bd.total,
                    raw_score=0.5,
                    label="Potential Fit",
                    label_probabilities={"Good Fit": 0.1, "Potential Fit": 0.8, "Bad Fit": 0.1},
                    category_match=True,
                    category_predicted="ENGINEERING",
                    category_confidence=0.9,
                    skill_overlap=feat.skill_overlap,
                    keyword_overlap=feat.keyword_overlap,
                    ner_skills=res_skills,
                    features=feat,
                    score_breakdown=bd,
                    metadata={"penalty_factor": 1.0},
                ))
            out.sort(key=lambda r: r.final_score, reverse=True)
            return out[:top_k]

        def rank_single(self, resume_text, job_description, job_category):
            return self.rank_candidates(job_description, job_category, [{"id": "single", "text": resume_text}], 1)[0]

    monkeypatch.setattr(api, "pipeline", StubEngine())
    monkeypatch.setattr(api, "RATE_LIMIT_PER_MINUTE", 0)
    monkeypatch.setattr(api, "MAX_PDF_BYTES", 100_000)

    pdf_a = _make_two_page_pdf(
        "Built production microservices in Python. Contact a@private.example",
        "Managed PostgreSQL clusters with high availability.",
    )
    pdf_b = _make_two_page_pdf(
        "Skills: Docker. No experience with Python or Kubernetes.",
        "Worked on documentation projects across engineering teams.",
    )

    client = TestClient(api.app)
    try:
        resp = client.post(
            "/rank/pdf",
            data={"job_description": "Requirements:\n- Python\n- PostgreSQL\nNice to Have:\n- k8s", "job_category": "ENGINEERING"},
            files=[
                ("files", ("dup.pdf", pdf_a, "application/pdf")),
                ("files", ("dup.pdf", pdf_b, "application/pdf")),
            ],
        )
        assert resp.status_code == 200
        body = resp.json()
        assert "a@private.example" not in resp.text
        assert body["jd_evidence"]["required_count"] == 2
        assert body["jd_evidence"]["preferred_count"] == 1
        assert [r["candidate_id"] for r in body["results"]] == ["dup.pdf#1", "dup.pdf#2"]
        assert len({r["document_id"] for r in body["results"]}) == 2

        top_ev = body["results"][0]["evidence"]
        assert top_ev["page_numbers_available"] is True
        by_lbl = {r["label"]: r for r in top_ev["requirements"]}
        assert by_lbl["Python"]["excerpts"][0]["page"] == 1
        assert by_lbl["PostgreSQL"]["excerpts"][0]["page"] == 2

        # Phase 1 score agreement check
        for r in body["results"]:
            comps = r["score_breakdown"]["components"]
            assert r["final_score"] == round(sum(c["contribution"] for c in comps), 4)

        # Single endpoint includes optional evidence without dropping legacy fields
        single = client.post(
            "/rank/single",
            json={
                "job_description": "Requirements: Python",
                "job_category": "ENGINEERING",
                "candidate_text": "Developed Python services.",
            },
        )
        assert single.status_code == 200
        s_data = single.json()
        assert s_data["category_match"] is True
        assert s_data["evidence"]["requirements"][0]["status"] == "demonstrated"
        assert s_data["jd_evidence"]["skill_count"] == 1

        # Diagnostics endpoint returns real Phase 2 aggregate data (or 404 if absent)
        diag = client.get("/diagnostics/phase2")
        expected_exists = (Path(__file__).resolve().parents[2] / "docs" / "phase2" / "results.json").is_file()
        if expected_exists:
            assert diag.status_code == 200
            d = diag.json()
            assert d["contains_private_data"] is False
            assert d["is_human_judgment"] is False
            assert "weighted" in d["ablations_macro"]
            assert "name_swap" in d["counterfactuals"]["perturbations"]
        else:
            assert diag.status_code == 404
    finally:
        client.close()


def _extended_skill_trie(tmp_path: Path) -> SkillTrie:
    db = tmp_path / "skill_ext.json"
    db.write_text(
        """
        {
          "skills": [
            {"name": "Python", "category": "programming_language", "aliases": ["python", "py"]},
            {"name": "SQL", "category": "database", "aliases": ["sql"]},
            {"name": "Docker", "category": "devops", "aliases": ["docker"]},
            {"name": "Kubernetes", "category": "devops", "aliases": ["kubernetes", "k8s"]},
            {"name": "C++", "category": "programming_language", "aliases": ["c++"]},
            {"name": "C#", "category": "programming_language", "aliases": ["c#"]},
            {"name": "C", "category": "programming_language", "aliases": ["c"]},
            {"name": ".NET", "category": "framework", "aliases": [".net", "dotnet"]},
            {"name": "Node.js", "category": "runtime", "aliases": ["node.js", "nodejs"]}
          ]
        }
        """,
        encoding="utf-8",
    )
    return SkillTrie(str(db))


@pytest.mark.parametrize(
    ("jd", "expected"),
    [
        ("Python is required. SQL is preferred.", {"Python": "required", "SQL": "preferred"}),
        ("Python required, SQL preferred", {"Python": "required", "SQL": "preferred"}),
        ("Required: Python; preferred: SQL", {"Python": "required", "SQL": "preferred"}),
        ("Python is required, while SQL is preferred.", {"Python": "required", "SQL": "preferred"}),
        ("Python is required and SQL is preferred", {"Python": "required", "SQL": "preferred"}),
        ("Python is not required", {"Python": "unspecified"}),
        ("Requirements:\n- Python is not required", {"Python": "unspecified"}),
        ("Python is not required, but preferred.", {"Python": "preferred"}),
        ("Required: Python, SQL, and Docker; preferred: Kubernetes", {
            "Python": "required", "SQL": "required", "Docker": "required", "Kubernetes": "preferred",
        }),
        ("Python, SQL, and Docker are required.", {
            "Python": "required", "SQL": "required", "Docker": "required",
        }),
        ("Required: Python, SQL, Preferred: Docker, Kubernetes", {
            "Python": "required", "SQL": "required", "Docker": "preferred", "Kubernetes": "preferred",
        }),
        ("Requirements:\n- Python. SQL is preferred.", {"Python": "required", "SQL": "preferred"}),
        ("Python required\nSQL", {"Python": "required", "SQL": "unspecified"}),
        ("Required: Python; preferred: SQL\nDocker", {
            "Python": "required", "SQL": "preferred", "Docker": "unspecified",
        }),
    ],
)
def test_jd_evidence_clause_scoped_priority_and_negation(jd, expected):
    ev = build_jd_evidence(jd, list(expected.keys()), extractor=None, scoring_mode="weighted")
    by_label = {r["label"]: r for r in ev["requirements"] if r["kind"] == "skill"}
    assert {k: by_label[k]["priority"] for k in expected} == expected
    for r in by_label.values():
        assert ev["source_text"][r["start"]:r["end"]] == r["exact_text"]
        assert r["snippet"][r["snippet_start"]:r["snippet_end"]] == r["exact_text"]


def test_jd_evidence_clause_scoped_years_and_degrees():
    jd = "5+ years of experience required, 8+ years preferred. B.S. required, M.S. preferred. Ph.D. is not required."
    ev = build_jd_evidence(jd, [], extractor=None, scoring_mode="weighted")
    by_label = {r["label"]: r for r in ev["requirements"]}
    assert by_label["5+ years experience"]["priority"] == "required"
    assert by_label["8+ years experience"]["priority"] == "preferred"
    assert by_label["Bachelor's degree"]["priority"] == "required"
    assert by_label["Master's degree"]["priority"] == "preferred"
    assert by_label["PhD / Doctorate"]["priority"] == "unspecified"


def test_candidate_evidence_scopes_demonstration_and_postposed_negation_no_spillover(tmp_path):
    trie = _extended_skill_trie(tmp_path)
    stub = SimpleNamespace(extract_skill_spans=trie.match_with_spans, get_skill_aliases=trie.get_aliases)

    # Case 1: sentence boundary & inline Skills: header (both dotted and flattened PDF text)
    for resume in (
        "Built a Python application. Skills: SQL",
        "Built a Python application Skills: SQL",
        "Built a Python application • Skills: SQL",
    ):
        jd_ev = build_jd_evidence("Python and SQL", ["Python", "SQL"], extractor=stub)
        ev = build_candidate_evidence(resume, jd_ev, extractor=stub, matched_job_skills=["Python", "SQL"])
        by_label = {r["label"]: r for r in ev["requirements"]}
        assert by_label["Python"]["status"] == "demonstrated", resume
        assert by_label["SQL"]["status"] == "mentioned", resume

    # Case 2: postposed negations
    resume_neg = "Python: no experience. SQL: none. Docker: N/A. Kubernetes (0 years)."
    jd_ev2 = build_jd_evidence("Python, SQL, Docker, Kubernetes", ["Python", "SQL", "Docker", "Kubernetes"], extractor=stub)
    ev2 = build_candidate_evidence(
        resume_neg,
        jd_ev2,
        extractor=stub,
        matched_job_skills=["Python", "SQL", "Docker", "Kubernetes"],
    )
    by_label2 = {r["label"]: r for r in ev2["requirements"]}
    for skill in ("Python", "SQL", "Docker", "Kubernetes"):
        assert by_label2[skill]["status"] == "negated", skill
        assert by_label2[skill]["score_caveat"] is not None

    # Case 3: postposed negation must NOT spill backwards onto an earlier skill in same line
    resume_mixed = "Python: 5 years, SQL: none. No experience with Docker, Kubernetes: 3 years."
    ev3 = build_candidate_evidence(resume_mixed, jd_ev2, extractor=stub)
    by_label3 = {r["label"]: r for r in ev3["requirements"]}
    assert by_label3["Python"]["status"] == "mentioned"
    assert by_label3["SQL"]["status"] == "negated"
    assert by_label3["Docker"]["status"] == "negated"
    assert by_label3["Kubernetes"]["status"] == "mentioned"

    # Case 4: left negation must NOT spill past period or action verb
    resume_left = "No experience with Python, Docker. Built APIs with SQL."
    ev4 = build_candidate_evidence(resume_left, jd_ev2, extractor=stub)
    by_label4 = {r["label"]: r for r in ev4["requirements"]}
    assert by_label4["Python"]["status"] == "negated"
    assert by_label4["Docker"]["status"] == "negated"
    assert by_label4["SQL"]["status"] == "demonstrated"

    # Case 5: technical names and aliases preserved without dotted-sentence splitting or C/C++ collision
    resume_tech = "Developed C++ and C# services on .NET with Node.js and k8s. C: none."
    jd_tech = build_jd_evidence(
        "C++, C#, .NET, Node.js, Kubernetes, C",
        ["C++", "C#", ".NET", "Node.js", "Kubernetes", "C"],
        extractor=None,
    )
    ev_tech = build_candidate_evidence(resume_tech, jd_tech, extractor=None)
    bt = {r["label"]: r for r in ev_tech["requirements"]}
    assert bt["C++"]["status"] == "demonstrated"
    assert bt["C#"]["status"] == "demonstrated"
    assert bt[".NET"]["status"] == "demonstrated"
    assert bt["Node.js"]["status"] == "demonstrated"
    assert bt["C"]["status"] == "negated"
    # Alias preservation through extractor
    jd_alias = build_jd_evidence("Kubernetes", ["Kubernetes"], extractor=stub)
    ev_alias = build_candidate_evidence("Built clusters using k8s.", jd_alias, extractor=stub)
    k_req = ev_alias["requirements"][0]
    assert k_req["status"] == "demonstrated"
    assert k_req["match_type"] == "alias"
    assert k_req["matched_surface"] == "k8s"
