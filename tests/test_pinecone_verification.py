import unittest
from types import SimpleNamespace
from unittest.mock import patch

from langchain_core.documents import Document

from app.rag import vectorstore


class PineconeVisibilityTests(unittest.TestCase):
    def _run(self, visible_on_call, *, metadata_override=None, timeout=False):
        expected = [f"chunk-{i}" for i in range(3)]
        chunks = [Document(page_content="x", metadata={
            "chunk_id": chunk_id, "document_id": "doc", "generation_id": "gen",
            "source_filename": "guide.pdf", "access_level": "shared",
        }) for chunk_id in expected]

        class Index:
            calls = 0
            def fetch(self, *, ids, namespace):
                self.calls += 1
                vectors = {}
                if not timeout and self.calls >= visible_on_call:
                    for chunk_id in ids:
                        metadata = dict(next(c.metadata for c in chunks if c.metadata["chunk_id"] == chunk_id))
                        if metadata_override and chunk_id == expected[0]:
                            metadata.update(metadata_override)
                        vectors[chunk_id] = {"metadata": metadata}
                return {"vectors": vectors}

        index = Index()
        store = SimpleNamespace(index=index)
        with (patch.object(vectorstore, "get_vectorstore", return_value=store),
              patch.object(vectorstore, "add_documents", return_value=expected) as upsert,
              patch.object(vectorstore, "settings", SimpleNamespace(pinecone_namespace="test-ns")),
              patch.object(vectorstore.time, "sleep", side_effect=lambda _s: None),
              patch.object(vectorstore.time, "monotonic", side_effect=[0, *([0] * 200), 61])):
            if timeout or metadata_override:
                with self.assertRaises(RuntimeError):
                    vectorstore.upsert_generation_documents(chunks)
            else:
                self.assertEqual(vectorstore.upsert_generation_documents(chunks), expected)
            upsert.assert_called_once()
        return index.calls

    def test_vectors_visible_immediately(self):
        self.assertEqual(self._run(1), 1)

    def test_vectors_visible_after_second_fetch(self):
        self.assertEqual(self._run(2), 2)

    def test_vectors_visible_after_multiple_retries(self):
        self.assertEqual(self._run(4), 4)

    def test_permanently_missing_vectors_time_out(self):
        self._run(99, timeout=True)

    def test_incorrect_generation_metadata_is_rejected(self):
        self._run(1, metadata_override={"generation_id": "wrong"})

    def test_incorrect_access_level_is_rejected(self):
        self._run(1, metadata_override={"access_level": "admin_only"})


if __name__ == "__main__":
    unittest.main()
