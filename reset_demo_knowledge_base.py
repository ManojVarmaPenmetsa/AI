"""Explicitly clear this demo app's Pinecone namespace and document registry."""

from __future__ import annotations

import sqlite3
import sys
import time

from pinecone import Pinecone

from app.core.config import get_settings


PROJECT_INDEX = "fde-it-support-rag"
PROJECT_NAMESPACE = "company-it-kb"
CONFIRMATION = f"{PROJECT_INDEX}/{PROJECT_NAMESPACE}"


def _vector_count(stats, namespace: str) -> int:
    namespaces = getattr(stats, "namespaces", None)
    if namespaces is None and isinstance(stats, dict):
        namespaces = stats.get("namespaces", {})
    summary = (namespaces or {}).get(namespace, {})
    count = summary.get("vector_count", 0) if isinstance(summary, dict) else getattr(summary, "vector_count", 0)
    return int(count or 0)


def main() -> int:
    settings = get_settings()
    if (settings.pinecone_index_name, settings.pinecone_namespace) != (
        PROJECT_INDEX,
        PROJECT_NAMESPACE,
    ):
        print("Refusing reset: configured index/namespace do not match this demo project target.")
        return 2
    if not settings.pinecone_api_key:
        print("Refusing reset: PINECONE_API_KEY is not configured.")
        return 2

    print(f"Index: {PROJECT_INDEX}")
    print(f"Namespace: {PROJECT_NAMESPACE}")
    confirmation = input(f"Type {CONFIRMATION!r} to clear this namespace and document registry: ")
    if confirmation.strip() != CONFIRMATION:
        print("Reset cancelled; no data was changed.")
        return 1

    registry_path = settings.document_registry_db_path
    with sqlite3.connect(registry_path, timeout=10) as db:
        tables = {
            row[0]
            for row in db.execute(
                "SELECT name FROM sqlite_master WHERE type=?", ("table",)
            )
        }
        required = {"documents", "document_generations", "document_locks"}
        if not required.issubset(tables):
            print("Refusing reset: expected document registry tables are missing.")
            return 2
        prior_counts = {
            table: db.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            for table in sorted(required)
        }
    if prior_counts["document_locks"]:
        print("Refusing reset: a document ingestion lock is active.")
        return 2

    pc = Pinecone(api_key=settings.pinecone_api_key)
    index_names = {item["name"] for item in pc.list_indexes()}
    if PROJECT_INDEX not in index_names:
        print("Refusing reset: configured project index does not exist.")
        return 2
    index = pc.Index(PROJECT_INDEX)
    before = index.describe_index_stats()
    before_count = _vector_count(before, PROJECT_NAMESPACE)
    namespaces = getattr(before, "namespaces", None)
    if namespaces is None and isinstance(before, dict):
        namespaces = before.get("namespaces", {})
    known_namespaces = set((namespaces or {}).keys())
    if known_namespaces and known_namespaces != {PROJECT_NAMESPACE}:
        print("Refusing reset: the project index contains an unexpected namespace.")
        return 2
    if before_count:
        index.delete(delete_all=True, namespace=PROJECT_NAMESPACE)
        deadline = time.monotonic() + 90
        while time.monotonic() < deadline:
            after_count = _vector_count(index.describe_index_stats(), PROJECT_NAMESPACE)
            if after_count == 0:
                break
            time.sleep(2)
        else:
            print("Namespace did not report empty; document registry was left unchanged.")
            return 2

    with sqlite3.connect(registry_path, timeout=10) as db:
        db.execute("PRAGMA foreign_keys = ON")
        db.execute("BEGIN IMMEDIATE")
        db.execute("DELETE FROM document_generations")
        db.execute("DELETE FROM document_locks")
        db.execute("DELETE FROM documents")
        db.commit()

    after_count = _vector_count(index.describe_index_stats(), PROJECT_NAMESPACE)
    cleared = max(0, before_count - after_count)
    print(f"Vectors reported before reset: {before_count}")
    print(f"Vectors reported after reset: {after_count}")
    print(f"Vectors cleared (provider count): {cleared}")
    print(f"Document registry rows cleared: {prior_counts}")
    print(f"Registry reset: {registry_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
