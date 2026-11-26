import time
import logging
from app.services.document_registry import DocumentRegistry, validate_access_level
from pinecone import Pinecone, ServerlessSpec
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_core.runnables import RunnableLambda
from app.core.config import get_settings

settings = get_settings()
logger = logging.getLogger(__name__)
PINECONE_VERIFY_TIMEOUT_SECONDS = 60.0
PINECONE_VERIFY_INITIAL_DELAY_SECONDS = 1.0
PINECONE_VERIFY_MAX_DELAY_SECONDS = 10.0


_embeddings = None
_vectorstore = None


EMBEDDING_DIMENSIONS = {
    "text-embedding-3-small": 1536,
    "text-embedding-3-large": 3072,
    "text-embedding-ada-002": 1536,
    "all-minilm-l6-v2": 384,
}



def get_embedding_dimension(model_name: str | None = None) -> int:
    name = (model_name or settings.embedding_model or "").strip()
    if not name:
        raise RuntimeError("Embedding model is not configured")

    normalized = name.lower()
    if normalized in EMBEDDING_DIMENSIONS:
        return EMBEDDING_DIMENSIONS[normalized]
    if "text-embedding-3-small" in normalized:
        return 1536
    if "text-embedding-3-large" in normalized:
        return 3072
    if "text-embedding-ada-002" in normalized:
        return 1536
    if "all-minilm" in normalized:
        return 384

    raise ValueError(
        f"Unsupported embedding model '{model_name or settings.embedding_model}' for Pinecone. "
        "Add the matching dimension to EMBEDDING_DIMENSIONS."
    )



def get_embeddings():
    global _embeddings
    if _embeddings is None:
        _embeddings = HuggingFaceEmbeddings(
            model_name=settings.embedding_model,
            encode_kwargs={"normalize_embeddings": True},
        )
    return _embeddings




def ensure_index():
    if not settings.pinecone_api_key:
        raise RuntimeError("PINECONE_API_KEY is missing")

    desired_dimension = get_embedding_dimension()
    pc = Pinecone(api_key=settings.pinecone_api_key)
    names = [x["name"] for x in pc.list_indexes()]

    if settings.pinecone_index_name in names:
        index_info = pc.describe_index(settings.pinecone_index_name)
        current_dimension = getattr(index_info, "dimension", None)
        if current_dimension is None and isinstance(index_info, dict):
            current_dimension = index_info.get("dimension")

        if current_dimension is not None and current_dimension != desired_dimension:
            raise RuntimeError(
                f"Pinecone index '{settings.pinecone_index_name}' has dimension "
                f"{current_dimension}, but embedding model '{settings.embedding_model}' "
                f"produces {desired_dimension} dimensions. Choose a new index name or "
                "migrate the index; this app will not delete existing index data."
            )

    if settings.pinecone_index_name not in [x["name"] for x in pc.list_indexes()]:
        pc.create_index(
            name=settings.pinecone_index_name,
            dimension=desired_dimension,
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1"),
        )
        while not pc.describe_index(settings.pinecone_index_name).status["ready"]:
            time.sleep(1)

    return pc.Index(settings.pinecone_index_name)





def get_vectorstore():
    global _vectorstore
    if _vectorstore is None:
        index = ensure_index()
        _vectorstore = PineconeVectorStore(
            index=index,
            embedding=get_embeddings(),
            namespace=settings.pinecone_namespace,
        )
    return _vectorstore



def get_retriever(role: str = "user"):
    if role not in {"user", "admin"}:
        raise ValueError("Invalid retrieval role")
    registry = DocumentRegistry(settings.document_registry_db_path)
    active_filter = registry.active_generation_filter(role)
    if active_filter is None:
        # Do not query Pinecone with a permissive/empty filter when the
        # registry has no active generations.
        return RunnableLambda(lambda _query: [])
    return get_vectorstore().as_retriever(
        search_kwargs={
            "k": max(settings.top_k, settings.retrieval_candidate_k),
            "filter": active_filter,
        }
    )



def add_documents(chunks):
    _validate_chunk_metadata(chunks)
    store = get_vectorstore()
    ids = [
        str(doc.metadata.get("chunk_id") or _fallback_chunk_id(doc))
        for doc in chunks
    ]
    return store.add_documents(chunks, ids=ids)


def _validate_chunk_metadata(chunks) -> None:
    """Require lifecycle identity and provenance before any vector is indexed."""
    for position, document in enumerate(chunks):
        metadata = getattr(document, "metadata", None)
        if not isinstance(metadata, dict):
            raise ValueError(f"Chunk {position} is missing metadata")
        for key in ("document_id", "generation_id", "source_filename"):
            value = metadata.get(key)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"Chunk {position} is missing required {key} metadata")
        try:
            metadata["access_level"] = validate_access_level(metadata.get("access_level"))
        except ValueError as exc:
            raise ValueError(f"Chunk {position} has invalid access_level metadata") from exc
        page = metadata.get("page_number", metadata.get("page"))
        if page is not None:
            if isinstance(page, bool) or not isinstance(page, int) or page < 1:
                raise ValueError(f"Chunk {position} has invalid page metadata")
            if metadata.get("page") is not None and metadata.get("page") != page:
                raise ValueError(f"Chunk {position} has conflicting page metadata")
            metadata["page_number"] = page

    if chunks:
        first = chunks[0].metadata
        identity = tuple(first[key] for key in ("document_id", "generation_id", "source_filename", "access_level"))
        if any(
            tuple(chunk.metadata[key] for key in ("document_id", "generation_id", "source_filename", "access_level")) != identity
            for chunk in chunks[1:]
        ):
            raise ValueError("Chunks in a generation must share lifecycle and access metadata")


def upsert_generation_documents(chunks) -> list[str]:
    """Upsert and fetch-verify every expected ID before a generation can activate."""
    _validate_chunk_metadata(chunks)
    expected = [str(doc.metadata.get("chunk_id") or "") for doc in chunks]
    if not expected or len(expected) != len(set(expected)):
        raise ValueError("Generation has no chunks or contains duplicate chunk IDs")
    if any(not chunk_id for chunk_id in expected):
        raise ValueError("Generation contains a chunk without a chunk ID")
    returned = add_documents(chunks)
    if returned is None or set(map(str, returned)) != set(expected) or len(returned) != len(expected):
        raise RuntimeError("Pinecone did not confirm every expected chunk ID")

    index = get_vectorstore().index
    documents_by_id = {str(doc.metadata["chunk_id"]): doc for doc in chunks}
    pending = set(expected)
    verified: set[str] = set()
    deadline = time.monotonic() + PINECONE_VERIFY_TIMEOUT_SECONDS
    delay = PINECONE_VERIFY_INITIAL_DELAY_SECONDS
    while pending:
        found = {}
        pending_ids = sorted(pending)
        for offset in range(0, len(pending_ids), 100):
            batch = pending_ids[offset:offset + 100]
            fetched = index.fetch(ids=batch, namespace=settings.pinecone_namespace)
            vectors = fetched.get("vectors", {}) if isinstance(fetched, dict) else getattr(fetched, "vectors", {})
            found.update(vectors or {})
        missing = pending - set(found)
        for chunk_id in pending - missing:
            vector = found[chunk_id]
            metadata = vector.get("metadata") if isinstance(vector, dict) else getattr(vector, "metadata", None)
            expected_metadata = documents_by_id[chunk_id].metadata
            if not isinstance(metadata, dict) or any(
                metadata.get(key) != expected_metadata.get(key)
                for key in ("document_id", "generation_id", "source_filename", "access_level")
            ):
                raise RuntimeError(f"Pinecone verification found incorrect metadata for vector {chunk_id}")
            if "page_number" in expected_metadata and metadata.get("page_number") != expected_metadata["page_number"]:
                raise RuntimeError(f"Pinecone verification found incorrect page metadata for vector {chunk_id}")
            verified.add(chunk_id)
        pending = missing
        logger.info("Pinecone verification: %d/%d vectors visible.", len(verified), len(expected))
        if not pending:
            break
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            sample = sorted(pending)[:5]
            raise RuntimeError(
                f"Pinecone verification timed out: {len(verified)}/{len(expected)} verified; "
                f"{len(pending)} vectors still missing (sample IDs: {sample})"
            )
        time.sleep(min(delay, remaining))
        delay = min(delay * 2, PINECONE_VERIFY_MAX_DELAY_SECONDS)
    return expected


def delete_inactive_document_generations(document_id: str, active_generation_id: str) -> None:
    """Delete only inactive/legacy vectors belonging to this registered document."""
    index = get_vectorstore().index
    index.delete(
        namespace=settings.pinecone_namespace,
        filter={"document_id": document_id, "generation_id": {"$ne": active_generation_id}},
    )


def delete_vector_ids(ids: list[str]) -> None:
    if not ids:
        return
    get_vectorstore().index.delete(ids=ids, namespace=settings.pinecone_namespace)


def update_generation_access_level(
    registry: DocumentRegistry,
    document_id: str,
    generation_id: str,
    access_level: str,
) -> None:
    """Update and verify every active-generation vector's access metadata."""
    access_level = validate_access_level(access_level)
    document = registry.get_document(document_id)
    if document is None:
        raise LookupError("Document not found")
    if document["active_generation_id"] != generation_id:
        raise RuntimeError("Only the active generation can be reclassified")
    chunk_ids = registry.generation_chunk_ids(generation_id)
    if not chunk_ids:
        raise RuntimeError("Active document generation has no registered chunks")
    index = get_vectorstore().index
    for offset in range(0, len(chunk_ids), 100):
        batch = chunk_ids[offset:offset + 100]
        fetched = index.fetch(ids=batch, namespace=settings.pinecone_namespace)
        vectors = fetched.get("vectors", {}) if isinstance(fetched, dict) else getattr(fetched, "vectors", {})
        for chunk_id in batch:
            vector = (vectors or {}).get(chunk_id)
            metadata = vector.get("metadata") if isinstance(vector, dict) else getattr(vector, "metadata", None)
            if not isinstance(metadata, dict) or any(
                metadata.get(key) != expected
                for key, expected in (
                    ("document_id", document_id),
                    ("generation_id", generation_id),
                    ("source_filename", document["source_filename"]),
                )
            ):
                raise RuntimeError("Vector metadata does not match the registered generation")
    for chunk_id in chunk_ids:
        index.update(
            id=chunk_id,
            set_metadata={"access_level": access_level},
            namespace=settings.pinecone_namespace,
        )

    for offset in range(0, len(chunk_ids), 100):
        batch = chunk_ids[offset:offset + 100]
        fetched = index.fetch(ids=batch, namespace=settings.pinecone_namespace)
        vectors = fetched.get("vectors", {}) if isinstance(fetched, dict) else getattr(fetched, "vectors", {})
        for chunk_id in batch:
            vector = (vectors or {}).get(chunk_id)
            metadata = vector.get("metadata") if isinstance(vector, dict) else getattr(vector, "metadata", None)
            if not isinstance(metadata, dict) or metadata.get("access_level") != access_level:
                raise RuntimeError("Pinecone access metadata verification failed")


def _fallback_chunk_id(document):
    import hashlib

    source = str(document.metadata.get("source") or "")
    page = str(document.metadata.get("page") or "")
    content = document.page_content
    return hashlib.sha256(f"{source}|{page}|{content}".encode("utf-8")).hexdigest()


def delete_document_vectors(document_id: str) -> None:
    store = get_vectorstore()
    store.index.delete(
        namespace=settings.pinecone_namespace,
        filter={"document_id": document_id},
    )


def delete_legacy_source_vectors(source: str) -> None:
    """Clean up vectors created before document IDs and versions were added."""
    store = get_vectorstore()
    store.index.delete(
        namespace=settings.pinecone_namespace,
        filter={"source": {"$eq": source}},
    )


def delete_obsolete_document_versions(document_id: str, current_version: str) -> None:
    store = get_vectorstore()
    store.index.delete(
        namespace=settings.pinecone_namespace,
        filter={
            "document_id": document_id,
            "document_version": {"$ne": current_version},
        },
    )
