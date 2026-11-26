from __future__ import annotations

import sqlite3
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from fastapi.testclient import TestClient

from app import main as app_main
from app.core.config import get_settings
from app.services import audit
from app.services.authentication import SESSION_COOKIE_NAME
from app.api.routes import (
    _safe_chat_citations,
    _safe_citation_url,
    _safe_trace,
    _safe_web_references,
    _write_query_audit_safely,
)


class AuditDatabaseTests(unittest.TestCase):
    def test_citation_url_validation_accepts_only_valid_http_urls(self):
        self.assertEqual(_safe_citation_url("https://example.com/a?x=1"), "https://example.com/a?x=1")
        self.assertEqual(_safe_citation_url("http://example.com"), "http://example.com")
        for value in (
            "javascript:alert(1)",
            "data:text/html,<script>alert(1)</script>",
            "vbscript:msgbox(1)",
            "https:///missing-host",
            "https://example.com:99999/path",
            "https://example.com/%zz",
            "//example.com/path",
            "ftp://example.com/file",
            "https://user:pass@example.com/",
        ):
            with self.subTest(url=value):
                self.assertEqual(_safe_citation_url(value), "")

    def test_chat_citations_preserve_text_but_clear_unsafe_links(self):
        citations = _safe_chat_citations([
            {"title": "Docs <script>alert('&')</script>", "url": "https://example.com", "type": "web"},
            {"title": "Unsafe <b>title</b>", "url": "javascript:alert(1)", "type": "web"},
        ])
        self.assertEqual(citations[0]["url"], "https://example.com")
        self.assertEqual(citations[0]["title"], "Docs <script>alert('&')</script>")
        self.assertEqual(citations[1]["url"], "")
        self.assertEqual(citations[1]["title"], "Unsafe <b>title</b>")

    def test_frontend_builds_citation_links_with_dom_properties(self):
        source = (Path(__file__).parents[1] / "static" / "js" / "app.js").read_text(encoding="utf-8")
        self.assertIn("const url=safeCitationUrl(citation?.url)", source)
        self.assertIn("link.href=url", source)
        self.assertIn("link.textContent=title", source)
        self.assertIn("label.textContent=title", source)
        self.assertNotIn('href="${escapeHtml(c.url)}"', source)

    def test_audit_write_failure_is_swallowed_for_chat_and_does_not_expose_error(self):
        with patch("app.api.routes.write_audit", side_effect=RuntimeError("sensitive database detail")):
            _write_query_audit_safely("question", "failed", [], request_id="req-1")

    def test_audit_sanitizers_remove_rewritten_queries_and_url_parameters(self):
        self.assertEqual(_safe_trace(["Query rewrite → sensitive search text", "KB evidence grade → GOOD"]), ["Query rewrite", "KB evidence grade → GOOD"])
        self.assertEqual(_safe_web_references([
            {"type": "web", "title": "Docs", "url": "https://example.com/path?token=secret#section"},
            {"type": "web", "title": "Bad", "url": "javascript:alert(1)"},
        ]), [{"title": "Docs", "url": "https://example.com/path", "type": "web"}])

    def test_migration_preserves_legacy_rows_and_adds_filter_indexes(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "audit.db"
            connection = sqlite3.connect(path)
            connection.execute("CREATE TABLE query_audit (id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT NOT NULL, question TEXT NOT NULL, source_used TEXT NOT NULL, trace_json TEXT NOT NULL)")
            connection.execute("INSERT INTO query_audit(created_at, question, source_used, trace_json) VALUES ('2026-01-01T00:00:00+00:00', 'old question', 'insufficient_evidence', '[]')")
            connection.execute("CREATE TABLE ingestion_audit (id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT NOT NULL, document_id TEXT NOT NULL, source_filename TEXT NOT NULL, document_version TEXT NOT NULL, status TEXT NOT NULL, vision_status TEXT NOT NULL, diagnostics_json TEXT NOT NULL)")
            connection.commit()
            connection.close()
            with patch.object(audit, "settings", SimpleNamespace(audit_db_path=str(path))):
                audit.init_db()
                audit.write_audit(
                    "sensitive question", "private_kb", ["Query rewrite"],
                    request_id="req-1", conversation_id="conv-1", selected_route="kb",
                    retrieval_results=[{"source": "guide.pdf", "page": 2, "chunk_id": "chunk-1"}],
                    evidence={"kb_grade": "good"}, latency_ms=21.5,
                    stage_timings_ms={"retrieve_kb": 4.2},
                )
                audit.write_audit("unknown policy", "insufficient_evidence", [], request_id="req-2")
                audit.write_ingestion_audit(
                    "doc-1", "guide.pdf", "version-1", "failed", "partial", ["stage:upsert"],
                    request_id="req-upload", latency_ms=50, error_category="upsert",
                )
                listed = audit.list_query_audit(conversation_id="conv-1")
                metrics = audit.audit_metrics()
                ingestion = audit.list_ingestion_audit(status="failed")
            connection = sqlite3.connect(path)
            try:
                legacy = connection.execute("SELECT question, source_used FROM query_audit WHERE id=1").fetchone()
                new_question = connection.execute("SELECT question, question_chars FROM query_audit WHERE request_id='req-1'").fetchone()
                indexes = {row[1] for row in connection.execute("PRAGMA index_list(query_audit)")}
            finally:
                connection.close()

        self.assertEqual(legacy, ("old question", "insufficient_evidence"))
        self.assertEqual(new_question, ("", len("sensitive question")))
        self.assertIn("idx_query_conversation_id", indexes)
        self.assertEqual(listed["total"], 1)
        self.assertEqual(listed["items"][0]["outcome"], "answered")
        self.assertEqual(listed["items"][0]["retrieval_results"][0]["page"], 2)
        self.assertEqual(metrics["query_requests"]["insufficient_evidence"], 2)
        self.assertEqual(metrics["ingestion_by_status"], {"failed": 1})
        self.assertEqual(ingestion["items"][0]["error_category"], "upsert")

    def test_admin_audit_endpoints_require_stored_admin_role(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            settings = get_settings().model_copy(update={
                "audit_db_path": str(Path(temp_dir) / "audit.db"),
                "conversation_db_path": str(Path(temp_dir) / "conversations.db"),
                "document_registry_db_path": str(Path(temp_dir) / "registry.db"),
                "upload_dir": str(Path(temp_dir) / "uploads"),
                "admin_email": "admin@example.test",
            })
            with (
                patch.object(app_main, "get_settings", return_value=settings),
                patch.object(audit, "settings", settings),
                patch("app.api.routes.settings", settings),
            ):
                with TestClient(app_main.create_app()) as client:
                    self.assertEqual(client.get("/api/auth/me").json(), {"authenticated": False})
                    unauthenticated_responses = (
                        client.post("/api/chat", json={"question": "hello"}),
                        client.post("/api/conversations"),
                        client.get("/api/conversations/not-owned"),
                        client.get("/api/admin/audit"),
                        client.get("/api/admin/audit/metrics"),
                        client.get("/api/admin/audit/ingestion"),
                        client.post("/api/ingest", files={"file": ("test.txt", b"sample", "text/plain")}),
                        client.delete("/api/ingest/123e4567-e89b-12d3-a456-426614174000"),
                    )
                    self.assertEqual([response.status_code for response in unauthenticated_responses], [401] * 8)
                    logout = client.post("/auth/logout", follow_redirects=False)
                    self.assertEqual(logout.status_code, 303)
                    self.assertEqual(client.get("/api/auth/me").json(), {"authenticated": False})

                    store = client.app.state.authentication_store
                    normal_user = store.create_or_update_user(
                        {"sub": "normal-sub", "email": "user@example.test"},
                        admin_email=settings.admin_email,
                    )
                    self.assertEqual(normal_user["role"], "user")
                    normal_session, _ = store.create_session(normal_user["id"])
                    client.cookies.set(SESSION_COOKIE_NAME, normal_session)
                    for path in (
                        "/api/admin/audit?role=admin",
                        "/api/admin/audit/metrics?role=admin",
                        "/api/admin/audit/ingestion?role=admin",
                        "/api/admin/documents?role=admin",
                    ):
                        denied = client.get(
                            path,
                            headers={"X-Admin-Key": "legacy-key-must-not-grant-access"},
                        )
                        self.assertEqual(denied.status_code, 403, path)
                    denied = client.patch(
                        "/api/admin/documents/123e4567-e89b-12d3-a456-426614174000/access-level?role=admin",
                        json={"access_level": "shared", "role": "admin"},
                        headers={"X-Admin-Key": "legacy-key-must-not-grant-access"},
                    )
                    self.assertEqual(denied.status_code, 403)
                    denied = client.patch(
                        "/api/admin/documents/123e4567-e89b-12d3-a456-426614174000/display-name?role=admin",
                        json={"display_name": "Should Not Be Allowed"},
                    )
                    self.assertEqual(denied.status_code, 403)
                    with (
                        patch("app.api.routes.ask", return_value={
                            "answer": "normal-user answer",
                            "source_used": "direct",
                            "trace": [],
                            "citations": [],
                            "current_query": "hello",
                            "retrieval_results": [],
                            "kb_supporting_chunk_ids": [],
                        }) as ask,
                        patch("app.api.routes.write_audit"),
                    ):
                        response = client.post("/api/chat?role=admin", json={"question": "hello"})
                    self.assertEqual(response.status_code, 200, response.text)
                    self.assertEqual(ask.call_args.kwargs["access_role"], "user")
                    denied = client.post(
                        "/api/ingest?role=admin",
                        files={"file": ("test.txt", b"sample", "text/plain")},
                        data={"access_level": "shared"},
                        headers={"X-Admin-Key": "legacy-key-must-not-grant-access"},
                    )
                    self.assertEqual(denied.status_code, 403)
                    denied = client.delete(
                        "/api/ingest/123e4567-e89b-12d3-a456-426614174000?role=admin",
                        headers={"X-Admin-Key": "legacy-key-must-not-grant-access"},
                    )
                    self.assertEqual(denied.status_code, 403)
                    logout = client.post("/auth/logout", follow_redirects=False)
                    self.assertEqual(logout.status_code, 303)
                    self.assertEqual(client.get("/api/auth/me").json(), {"authenticated": False})

                    admin_user = store.create_or_update_user(
                        {"sub": "admin-sub", "email": " ADMIN@example.test  "},
                        admin_email=f" {settings.admin_email.upper()} ",
                    )
                    self.assertEqual(admin_user["role"], "admin")
                    admin_session, _ = store.create_session(admin_user["id"])
                    client.cookies.set(SESSION_COOKIE_NAME, admin_session)
                    self.assertTrue(client.get("/api/auth/me").json()["authenticated"])
                    review_document_id = client.app.state.document_registry.resolve_document("review.pdf")
                    classified = client.patch(
                        f"/api/admin/documents/{review_document_id}/access-level",
                        json={"access_level": "admin_only"},
                    )
                    self.assertEqual(classified.status_code, 200, classified.text)
                    self.assertEqual(classified.json()["access_level"], "admin_only")
                    renamed = client.patch(
                        f"/api/admin/documents/{review_document_id}/display-name",
                        json={"display_name": "Cold Storage Alert"},
                    )
                    self.assertEqual(renamed.status_code, 200, renamed.text)
                    self.assertEqual(renamed.json()["display_name"], "Cold Storage Alert")
                    listed = client.get("/api/admin/documents")
                    self.assertEqual(listed.status_code, 200, listed.text)
                    self.assertEqual(listed.json()["documents"][0]["access_level"], "admin_only")
                    listed_doc = listed.json()["documents"][0]
                    self.assertEqual(listed_doc["display_name"], "Cold Storage Alert")
                    self.assertEqual(listed_doc["source_filename"], "review.pdf")
                    with (
                        patch("app.api.routes.ask", return_value={
                            "answer": "Authenticated admin chat works.",
                            "source_used": "direct",
                            "trace": [],
                            "citations": [
                                {"title": "Trusted", "url": "https://example.test/page", "type": "web"},
                                {"title": "Unsafe title <b>text</b>", "url": "javascript:alert(1)", "type": "web"},
                            ],
                            "current_query": "hello",
                            "retrieval_results": [],
                            "kb_supporting_chunk_ids": [],
                        }) as admin_ask,
                        patch("app.api.routes.write_audit"),
                        patch("app.api.routes.read_messages", return_value=[]),
                    ):
                        admin_chat = client.post("/api/chat", json={"question": "hello"})
                        self.assertEqual(admin_chat.status_code, 200, admin_chat.text)
                        self.assertEqual(admin_ask.call_args.kwargs["access_role"], "admin")
                        self.assertEqual(
                            admin_chat.json()["citations"],
                            [
                                {"title": "Trusted", "url": "https://example.test/page", "type": "web"},
                                {"title": "Unsafe title <b>text</b>", "url": "", "type": "web"},
                            ],
                        )
                        admin_conversation_id = admin_chat.json()["conversation_id"]
                        own_history = client.get(
                            f"/api/conversations/{admin_conversation_id}"
                        )
                        self.assertEqual(own_history.status_code, 200, own_history.text)
                    for path in (
                        "/api/admin/audit",
                        "/api/admin/audit/metrics",
                        "/api/admin/audit/ingestion",
                    ):
                        response = client.get(path)
                        self.assertEqual(response.status_code, 200, response.text)
                        self.assertTrue(response.headers.get("X-Request-ID"))
                    self.assertEqual(response.json()["total"], 0)

                    parsed = SimpleNamespace(
                        page_count=1,
                        ocr_pages=[],
                        vision_pages=[],
                        visual_pages_detected=[],
                        vision_status="not_needed",
                        vision_failed_pages=[],
                    )
                    replacement = {
                        "result": parsed,
                        "chunks": [],
                        "ids": [],
                        "warnings": [],
                        "cleanup_pending": False,
                        "generation_id": "test-generation",
                    }
                    with (
                        patch("app.api.routes.replace_document", return_value=replacement),
                        patch("app.api.routes.write_ingestion_audit"),
                        patch("app.api.routes.delete_document_vectors") as delete_vectors,
                    ):
                        uploaded = client.post(
                            "/api/ingest",
                            files={"file": ("sample.txt", b"safe sample content", "text/plain")},
                        )
                        self.assertEqual(uploaded.status_code, 200, uploaded.text)
                        document_id = uploaded.json()["document_id"]
                        deleted = client.delete(f"/api/ingest/{document_id}")
                        self.assertEqual(deleted.status_code, 200, deleted.text)
                        delete_vectors.assert_called_once_with(document_id)


if __name__ == "__main__":
    unittest.main()
