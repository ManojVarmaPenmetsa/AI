from __future__ import annotations

import tempfile
import sqlite3
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from langchain_core.documents import Document

from app.rag import vectorstore
from app.services.document_registry import DocumentRegistry
from app.services.document_replacement import change_document_access_level


def _matches(filter_value: dict, metadata: dict) -> bool:
    if "$and" in filter_value:
        return all(_matches(clause, metadata) for clause in filter_value["$and"])
    if "$or" in filter_value:
        return any(_matches(clause, metadata) for clause in filter_value["$or"])
    return all(metadata.get(key) == value for key, value in filter_value.items())


class DocumentAccessTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.registry_path = str(Path(self.temp.name) / "registry.db")
        self.registry = DocumentRegistry(self.registry_path)

    def test_display_name_fallback_update_and_identity_stability(self):
        explicit_id = self.registry.resolve_document("scan.pdf", display_name="Cold Storage Alert")
        self.assertEqual(self.registry.get_document(explicit_id)["display_name"], "Cold Storage Alert")
        original_id = self.registry.resolve_document("hash-file.pdf")
        row = self.registry.get_document(original_id)
        self.assertEqual(row["display_name"], "hash-file.pdf")
        before_generation = self.registry.begin_generation(original_id, "same-content")
        self.registry.set_generation_status(before_generation, "upserted", chunk_ids=["vector-stable"])
        self.registry.activate_generation(original_id, before_generation, ["vector-stable"])
        self.registry.set_generation_status(before_generation, "active", chunk_ids=["vector-stable"])

        self.registry.set_display_name(original_id, "Cold Storage Alert")
        renamed = self.registry.get_document(original_id)
        self.assertEqual(renamed["display_name"], "Cold Storage Alert")
        self.assertEqual(renamed["source_filename"], "hash-file.pdf")
        self.assertEqual(renamed["active_generation_id"], before_generation)
        self.assertEqual(self.registry.generation_chunk_ids(before_generation), ["vector-stable"])
        listing = next(row for row in self.registry.list_documents() if row["document_id"] == original_id)
        self.assertEqual(listing["display_name"], "Cold Storage Alert")
        self.assertEqual(listing["status"], "active")

    def test_old_registry_rows_migrate_with_source_filename_fallback(self):
        path = str(Path(self.temp.name) / "old-registry.db")
        db = sqlite3.connect(path)
        with db:
            db.executescript("""
                CREATE TABLE documents (
                    document_id TEXT PRIMARY KEY, source_filename TEXT NOT NULL,
                    filename_key TEXT NOT NULL, active_generation_id TEXT,
                    active_version TEXT, access_level TEXT NOT NULL DEFAULT 'shared',
                    deleted INTEGER NOT NULL DEFAULT 0, created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                INSERT INTO documents(document_id, source_filename, filename_key, access_level, created_at, updated_at)
                VALUES ('doc-old','original.pdf','original.pdf','admin_only','now','now');
            """)
        db.close()
        migrated = DocumentRegistry(path)
        old = migrated.get_document("doc-old")
        self.assertEqual(old["display_name"], "original.pdf")
        self.assertEqual(old["access_level"], "admin_only")

    def _activate(self, filename: str, access_level: str) -> tuple[str, str, str]:
        document_id = self.registry.resolve_document(filename)
        generation_id = self.registry.begin_generation(document_id, f"version-{filename}")
        chunk_id = f"chunk-{filename}"
        self.registry.set_generation_status(
            generation_id, "upserted", chunk_ids=[chunk_id]
        )
        self.registry.activate_generation(
            document_id, generation_id, [chunk_id], access_level=access_level
        )
        return document_id, generation_id, chunk_id

    def test_retrieval_filters_enforce_shared_admin_only_and_pending_access(self):
        shared = self._activate("shared.pdf", "shared")
        admin_only = self._activate("admin.pdf", "admin_only")
        pending = self._activate("pending.pdf", "pending_review")
        deleted = self._activate("deleted.pdf", "shared")
        self.registry.mark_deleted(deleted[0])
        inactive = self.registry.begin_generation(shared[0], "inactive-version")

        candidates = [
            Document(page_content=filename, metadata={
                "document_id": identity[0], "generation_id": identity[1],
                "source_filename": filename, "access_level": level, "chunk_id": filename,
            })
            for filename, identity, level in (
                ("shared.pdf", shared, "shared"),
                ("admin.pdf", admin_only, "admin_only"),
                ("pending.pdf", pending, "pending_review"),
                ("deleted.pdf", deleted, "shared"),
            )
        ]
        candidates.extend([
            Document(page_content="missing access", metadata={
                "document_id": shared[0], "generation_id": shared[1],
                "source_filename": "shared.pdf", "chunk_id": "missing-level",
            }),
            Document(page_content="invalid access", metadata={
                "document_id": shared[0], "generation_id": shared[1],
                "source_filename": "shared.pdf", "access_level": "all_users",
                "chunk_id": "invalid-level",
            }),
            Document(page_content="unknown generation", metadata={
                "document_id": shared[0], "generation_id": "unknown-generation",
                "source_filename": "shared.pdf", "access_level": "shared",
                "chunk_id": "unknown-generation",
            }),
            Document(page_content="inactive generation", metadata={
                "document_id": shared[0], "generation_id": inactive,
                "source_filename": "shared.pdf", "access_level": "shared",
                "chunk_id": "inactive-generation",
            }),
        ])

        class FakeVectorStore:
            def as_retriever(self, *, search_kwargs):
                query_filter = search_kwargs["filter"]
                return SimpleNamespace(invoke=lambda _query: [
                    doc for doc in candidates if _matches(query_filter, doc.metadata)
                ])

        settings = SimpleNamespace(
            document_registry_db_path=self.registry_path,
            top_k=4,
            retrieval_candidate_k=12,
        )
        with (
            patch.object(vectorstore, "settings", settings),
            patch.object(vectorstore, "get_vectorstore", return_value=FakeVectorStore()),
        ):
            user_results = vectorstore.get_retriever("user").invoke("question")
            admin_results = vectorstore.get_retriever("admin").invoke("question")

        self.assertEqual({doc.metadata["chunk_id"] for doc in user_results}, {"shared.pdf"})
        self.assertEqual(
            {doc.metadata["chunk_id"] for doc in admin_results},
            {"shared.pdf", "admin.pdf"},
        )

    def test_new_documents_default_to_pending_review_and_invalid_role_fails_closed(self):
        document_id = self.registry.resolve_document("unclassified.pdf")
        self.assertEqual(self.registry.get_document(document_id)["access_level"], "pending_review")
        with self.assertRaisesRegex(ValueError, "Invalid retrieval role"):
            self.registry.active_generation_filter("superadmin")

    def test_existing_registry_rows_migrate_to_pending_review(self):
        legacy_path = str(Path(self.temp.name) / "legacy.db")
        db = sqlite3.connect(legacy_path)
        try:
            db.execute(
                "CREATE TABLE documents (document_id TEXT PRIMARY KEY, source_filename TEXT NOT NULL, "
                "filename_key TEXT NOT NULL, active_generation_id TEXT, active_version TEXT, "
                "deleted INTEGER NOT NULL DEFAULT 0, created_at TEXT NOT NULL, updated_at TEXT NOT NULL)"
            )
            db.execute(
                "INSERT INTO documents(document_id, source_filename, filename_key, created_at, updated_at) "
                "VALUES ('legacy-doc', 'legacy.pdf', 'legacy.pdf', 'old', 'old')"
            )
            db.commit()
        finally:
            db.close()
        migrated = DocumentRegistry(legacy_path)
        self.assertEqual(migrated.get_document("legacy-doc")["access_level"], "pending_review")

    def test_invalid_registry_classification_is_excluded(self):
        document_id, _generation_id, _chunk_id = self._activate("bad-class.pdf", "shared")
        db = sqlite3.connect(self.registry_path)
        try:
            db.execute("PRAGMA ignore_check_constraints=ON")
            db.execute(
                "UPDATE documents SET access_level='unrecognized' WHERE document_id=?",
                (document_id,),
            )
            db.commit()
        finally:
            db.close()
        self.assertIsNone(self.registry.active_generation_filter("user"))
        self.assertIsNone(self.registry.active_generation_filter("admin"))

    def test_access_change_ordering_is_restrictive_before_vector_updates(self):
        document_id, _generation_id, _chunk_id = self._activate("change.pdf", "shared")
        observed = []

        def update_vectors(_registry, _document_id, _generation_id, access_level):
            observed.append((access_level, self.registry.get_document(document_id)["access_level"]))

        with patch.object(vectorstore, "update_generation_access_level", side_effect=update_vectors):
            change_document_access_level(self.registry, document_id, "admin_only")
            change_document_access_level(self.registry, document_id, "shared")

        self.assertEqual(observed, [("admin_only", "pending_review"), ("shared", "pending_review")])
        self.assertEqual(self.registry.get_document(document_id)["access_level"], "shared")

    def test_classification_update_writes_and_verifies_every_vector(self):
        document_id, generation_id, chunk_id = self._activate("update.pdf", "pending_review")

        class FakeIndex:
            def __init__(self):
                self.vectors = {chunk_id: {"metadata": {
                    "document_id": document_id,
                    "generation_id": generation_id,
                    "source_filename": "update.pdf",
                    "access_level": "pending_review",
                }}}
                self.updated = []

            def fetch(self, *, ids, namespace):
                self.assert_namespace = namespace
                return {"vectors": {item: self.vectors[item] for item in ids if item in self.vectors}}

            def update(self, *, id, set_metadata, namespace):
                self.updated.append(id)
                self.vectors[id]["metadata"].update(set_metadata)

        index = FakeIndex()
        store = SimpleNamespace(index=index)
        settings = SimpleNamespace(pinecone_namespace="test-namespace")
        with (
            patch.object(vectorstore, "settings", settings),
            patch.object(vectorstore, "get_vectorstore", return_value=store),
        ):
            vectorstore.update_generation_access_level(
                self.registry, document_id, generation_id, "admin_only"
            )

        self.assertEqual(index.updated, [chunk_id])
        self.assertEqual(index.vectors[chunk_id]["metadata"]["access_level"], "admin_only")


if __name__ == "__main__":
    unittest.main()
