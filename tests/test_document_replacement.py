from __future__ import annotations

import hashlib
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from langchain_core.documents import Document

from app.rag import vectorstore
from app.services import document_replacement
from app.services.document_registry import DocumentRegistry
from app.services.document_replacement import ReplacementError, replace_document


class FakeVectorIndex:
    def __init__(self):
        self.records: dict[str, dict] = {}
        self.deleted_filters: list[dict] = []
        self.deleted_ids: list[str] = []
        self.guard = threading.Lock()

    def upsert(self, documents):
        with self.guard:
            for document in documents:
                self.records[document.metadata["chunk_id"]] = dict(document.metadata)

    def delete_inactive(self, document_id: str, active_generation_id: str):
        with self.guard:
            self.deleted_filters.append({
                "document_id": document_id,
                "generation_id": {"$ne": active_generation_id},
            })
            doomed = [
                chunk_id for chunk_id, metadata in self.records.items()
                if metadata.get("document_id") == document_id
                and metadata.get("generation_id") != active_generation_id
            ]
            for chunk_id in doomed:
                del self.records[chunk_id]

    def delete_ids(self, ids):
        with self.guard:
            self.deleted_ids.extend(ids)
            for chunk_id in ids:
                self.records.pop(chunk_id, None)


class DocumentReplacementTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.registry = DocumentRegistry(str(Path(self.temp.name) / "registry.db"))
        self.path = Path(self.temp.name) / "manual.pdf"
        self.pdf_bytes = b"synthetic-pdf-payload"
        self.path.write_bytes(self.pdf_bytes)
        self.store = FakeVectorIndex()
        self.original_upsert = vectorstore.upsert_generation_documents
        self.original_cleanup = vectorstore.delete_inactive_document_generations
        self.original_delete_ids = vectorstore.delete_vector_ids
        self.mock_upsert = patch.object(vectorstore, "upsert_generation_documents", self._upsert)
        self.mock_cleanup = patch.object(
            vectorstore, "delete_inactive_document_generations", self.store.delete_inactive
        )
        self.mock_delete_ids = patch.object(vectorstore, "delete_vector_ids", self.store.delete_ids)
        self.mock_upsert.start()
        self.mock_cleanup.start()
        self.mock_delete_ids.start()
        self.addCleanup(self.mock_upsert.stop)
        self.addCleanup(self.mock_cleanup.stop)
        self.addCleanup(self.mock_delete_ids.stop)
        self.output_factory = lambda _call: "Troubleshooting detail " * 15
        self.parser_calls = 0
        self.parser = patch.object(document_replacement, "ingest_file", self._parse)
        self.parser.start()
        self.addCleanup(self.parser.stop)

    def _parse(self, path, *, source_filename, document_id, generation_id):
        self.parser_calls += 1
        text = self.output_factory(self.parser_calls)
        doc = Document(
            page_content=text,
            metadata={
                "source": source_filename,
                "source_filename": source_filename,
                "document_id": document_id,
                "document_version": hashlib.sha256(self.pdf_bytes).hexdigest(),
                "generation_id": generation_id,
                "ingestion_timestamp": "2026-10-24T00:00:00+00:00",
                "page": 1,
                "content_type": "ocr",
                "provenance": "ocr_page",
            },
        )
        return SimpleNamespace(
            documents=[doc], warnings=[], vision_status="completed", page_count=1
        )

    def _upsert(self, chunks):
        self.store.upsert(chunks)
        return [chunk.metadata["chunk_id"] for chunk in chunks]

    def _document_id(self, filename="manual.pdf", **kwargs):
        document_id = self.registry.resolve_document(
            filename, legacy_id=hashlib.sha256(filename.casefold().encode()).hexdigest(), **kwargs
        )
        self.registry.set_access_level(document_id, "shared")
        return document_id

    def _replace(self, document_id):
        return replace_document(
            self.registry, self.path, "manual.pdf", self.pdf_bytes, document_id
        )

    def _active(self, document_id):
        with self.registry._connection() as db:
            row = db.execute(
                "SELECT active_generation_id FROM documents WHERE document_id=?",
                (document_id,),
            ).fetchone()
        return row[0]

    def test_same_pdf_twice_activates_one_replacement_generation(self):
        document_id = self._document_id()
        first = self._replace(document_id)
        first_ids = set(first["ids"])
        second = self._replace(document_id)
        self.assertNotEqual(first["generation_id"], second["generation_id"])
        self.assertEqual(self._active(document_id), second["generation_id"])
        self.assertTrue(first_ids.isdisjoint(set(second["ids"])))
        self.assertEqual(
            {meta["generation_id"] for meta in self.store.records.values()},
            {second["generation_id"]},
        )

    def test_replacement_preserves_access_and_all_chunks_share_generation_classification(self):
        document_id = self._document_id()
        self.registry.set_display_name(document_id, "Support Policy")
        first = replace_document(
            self.registry,
            self.path,
            "manual.pdf",
            self.pdf_bytes,
            document_id,
            access_level="admin_only",
        )
        self.assertTrue(all(chunk.metadata["access_level"] == "admin_only" for chunk in first["chunks"]))
        second = self._replace(document_id)
        self.assertEqual(self.registry.get_document(document_id)["access_level"], "admin_only")
        self.assertEqual(self.registry.get_document(document_id)["display_name"], "Support Policy")
        self.assertTrue(all(chunk.metadata["access_level"] == "admin_only" for chunk in second["chunks"]))
        self.assertEqual({chunk.metadata["generation_id"] for chunk in second["chunks"]}, {second["generation_id"]})

    def test_changed_ocr_or_vision_output_for_same_bytes_replaces_prior_chunks(self):
        document_id = self._document_id()
        self.output_factory = lambda call: f"OCR description variant {call}. " * 20
        first = self._replace(document_id)
        self.output_factory = lambda call: f"Vision description variant {call}. " * 20
        second = self._replace(document_id)
        self.assertEqual(first["document_version"], second["document_version"])
        self.assertNotEqual(first["ids"], second["ids"])
        self.assertEqual({m["generation_id"] for m in self.store.records.values()}, {second["generation_id"]})

    def test_shorter_new_generation_removes_old_extra_chunks(self):
        document_id = self._document_id()
        self.output_factory = lambda _call: "A" * 2500
        first = self._replace(document_id)
        self.assertGreater(len(first["ids"]), 1)
        self.output_factory = lambda _call: "Short replacement text."
        second = self._replace(document_id)
        self.assertLess(len(second["ids"]), len(first["ids"]))
        self.assertEqual({m["generation_id"] for m in self.store.records.values()}, {second["generation_id"]})

    def test_same_filename_can_resolve_to_two_distinct_documents(self):
        first = self._document_id()
        second = self._document_id(new_document=True)
        self.assertNotEqual(first, second)
        with self.assertRaisesRegex(ValueError, "More than one document"):
            self._document_id()
        self.assertEqual(self._document_id(document_id=second), second)

    def test_partial_upsert_keeps_old_active_and_retry_reuses_generation(self):
        document_id = self._document_id()
        first = self._replace(document_id)
        calls = {"count": 0}

        def fail_half(chunks):
            calls["count"] += 1
            self.store.upsert(chunks[:1])
            if calls["count"] == 1:
                raise RuntimeError("injected partial write")
            self.store.upsert(chunks[1:])
            return [chunk.metadata["chunk_id"] for chunk in chunks]

        self.output_factory = lambda _call: "replacement " * 100
        with patch.object(vectorstore, "upsert_generation_documents", fail_half):
            with self.assertRaises(ReplacementError) as caught:
                self._replace(document_id)
            self.assertEqual(caught.exception.stage, "upsert")
            self.assertEqual(self._active(document_id), first["generation_id"])
            retried = self._replace(document_id)
        self.assertEqual(retried["generation_id"], caught.exception.generation_id)
        self.assertEqual(self._active(document_id), retried["generation_id"])
        self.assertEqual({m["generation_id"] for m in self.store.records.values()}, {retried["generation_id"]})

    def test_activation_failure_preserves_previous_generation(self):
        document_id = self._document_id()
        first = self._replace(document_id)
        with patch.object(self.registry, "activate_generation", side_effect=RuntimeError("db down")):
            with self.assertRaises(ReplacementError) as caught:
                self._replace(document_id)
        self.assertEqual(caught.exception.stage, "activation")
        self.assertEqual(self._active(document_id), first["generation_id"])
        # New vectors exist but remain excluded by the persisted active pointer.
        self.assertEqual(
            self.registry.active_generation_filter()["$or"][0]["$and"][1]["generation_id"],
            first["generation_id"],
        )

    def test_cleanup_failure_keeps_new_generation_active_and_reports_pending(self):
        document_id = self._document_id()
        first = self._replace(document_id)
        with patch.object(vectorstore, "delete_inactive_document_generations", side_effect=RuntimeError("offline")):
            outcome = self._replace(document_id)
        self.assertTrue(outcome["cleanup_pending"])
        self.assertEqual(self._active(document_id), outcome["generation_id"])
        self.assertNotEqual(self._active(document_id), first["generation_id"])
        self.assertTrue(any("pending cleanup" in warning for warning in outcome["warnings"]))

    def test_same_document_uploads_are_serialized(self):
        document_id = self._document_id()
        active = 0
        max_active = 0
        counter_lock = threading.Lock()

        def slow_parse(*args, **kwargs):
            nonlocal active, max_active
            with counter_lock:
                active += 1
                max_active = max(max_active, active)
            time.sleep(0.12)
            try:
                return self._parse(*args, **kwargs)
            finally:
                with counter_lock:
                    active -= 1

        errors = []

        def run_one():
            try:
                self._replace(document_id)
            except Exception as exc:
                errors.append(exc)

        with patch.object(document_replacement, "ingest_file", slow_parse):
            workers = [threading.Thread(target=run_one) for _ in range(2)]
            for worker in workers:
                worker.start()
            for worker in workers:
                worker.join(timeout=10)
        self.assertFalse(errors)
        self.assertEqual(max_active, 1)

    def test_retrieval_filter_excludes_inactive_and_incomplete_generations(self):
        document_id = self._document_id()
        first = self._replace(document_id)
        incomplete = self.registry.begin_generation(document_id, "different-version")
        self.registry.set_generation_status(incomplete, "upsert_failed")
        unknown_document = self._document_id("unknown.pdf")
        unknown_generation = "not-registered-generation"
        second = self._replace(document_id)
        filter_value = self.registry.active_generation_filter()
        active_clause = next(
            clause for clause in filter_value["$or"]
            if clause.get("$and", [{}])[0].get("document_id") == document_id
        )
        self.assertEqual(active_clause["$and"][1]["generation_id"], second["generation_id"])
        self.assertNotIn(first["generation_id"], str(filter_value))
        self.assertNotIn(incomplete, str(filter_value))
        self.assertNotIn(unknown_document, str(filter_value))
        self.assertNotIn(unknown_generation, str(filter_value))

    def test_empty_registry_excludes_legacy_and_unknown_generation_vectors(self):
        document_id = self._document_id()
        filter_value = self.registry.active_generation_filter()
        self.assertIsNone(filter_value)

    def test_deleted_document_and_unknown_generations_are_excluded(self):
        document_id = self._document_id()
        active = self._replace(document_id)
        self.registry.mark_deleted(document_id)
        filter_value = self.registry.active_generation_filter()
        self.assertIsNone(filter_value)
        self.assertNotIn(document_id, str(filter_value))
        self.assertNotIn(active["generation_id"], str(filter_value))

    def test_new_generation_is_only_retrievable_after_activation(self):
        document_id = self._document_id()
        first = self._replace(document_id)
        second_generation = self.registry.begin_generation(document_id, "new-version")
        self.registry.set_generation_status(
            second_generation, "upserted", chunk_ids=["new-chunk"]
        )
        before_activation = self.registry.active_generation_filter()
        self.assertIn(first["generation_id"], str(before_activation))
        self.assertNotIn(second_generation, str(before_activation))

        self.registry.activate_generation(document_id, second_generation, ["new-chunk"])
        after_activation = self.registry.active_generation_filter()
        self.assertIn(second_generation, str(after_activation))
        self.assertNotIn(first["generation_id"], str(after_activation))

    def test_vector_index_requires_complete_lifecycle_metadata(self):
        valid = Document(
            page_content="valid chunk",
            metadata={
                "chunk_id": "chunk-1",
                "document_id": "doc-1",
                "generation_id": "gen-1",
                "source_filename": "guide.pdf",
                "access_level": "shared",
                "page": 2,
            },
        )
        vectorstore._validate_chunk_metadata([valid])
        self.assertEqual(valid.metadata["page_number"], 2)

        with patch.object(
            vectorstore,
            "get_vectorstore",
            side_effect=AssertionError("invalid chunks must be rejected before indexing"),
        ):
            for missing in ("document_id", "generation_id", "source_filename"):
                metadata = dict(valid.metadata)
                metadata.pop(missing)
                with self.subTest(missing=missing):
                    with self.assertRaisesRegex(ValueError, f"required {missing} metadata"):
                        vectorstore.add_documents([
                            Document(page_content="invalid", metadata=metadata)
                        ])

    def test_upsert_fetch_verification_checks_vector_metadata(self):
        chunk = Document(
            page_content="verified chunk",
            metadata={
                "chunk_id": "chunk-verify",
                "document_id": "doc-verify",
                "generation_id": "gen-verify",
                "source_filename": "verify.pdf",
                "access_level": "shared",
                "page_number": 1,
            },
        )

        class FakeIndex:
            def fetch(self, *, ids, namespace):
                self.namespace = namespace
                return {"vectors": {chunk_id: {"metadata": dict(chunk.metadata)} for chunk_id in ids}}

        class FakeStore:
            index = FakeIndex()

            def add_documents(self, documents, ids):
                return ids

        with patch.object(vectorstore, "get_vectorstore", return_value=FakeStore()):
            self.assertEqual(vectorstore.upsert_generation_documents([chunk]), ["chunk-verify"])


if __name__ == "__main__":
    unittest.main()
