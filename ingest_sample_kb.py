from pathlib import Path
from app.core.config import get_settings
from app.services.ingestion import SUPPORTED, stable_document_id
from app.services.document_registry import DocumentRegistry
from app.services.document_replacement import replace_document
from app.services.document_registry import validate_access_level

settings = get_settings()

# Keep sample audiences explicit. Unconfirmed documents stay out of RAG until
# an administrator reviews and classifies them.
SAMPLE_DOCUMENT_ACCESS_LEVELS = {
    "company_it_handbook.md": "pending_review",
    "service_desk_runbook.md": "pending_review",
}

folder = Path(settings.sample_kb_dir)
files = [
    path
    for path in folder.iterdir()
    if path.is_file() and path.suffix.lower() in SUPPORTED
]
if not files:
    raise FileNotFoundError(
        f"No supported sample documents found in {folder}. "
        f"Supported extensions: {', '.join(sorted(SUPPORTED))}"
    )
unclassified = [path.name for path in files if path.name not in SAMPLE_DOCUMENT_ACCESS_LEVELS]
if unclassified:
    raise ValueError(f"Add explicit access-level configuration for sample files: {', '.join(unclassified)}")

warnings = []
registry = DocumentRegistry(settings.document_registry_db_path)
chunk_count = 0
vector_count = 0

for path in files:
    access_level = validate_access_level(SAMPLE_DOCUMENT_ACCESS_LEVELS[path.name])
    document_id = registry.resolve_document(
        path.name, legacy_id=stable_document_id(path.name)
    )
    outcome = replace_document(
        registry,
        path,
        path.name,
        path.read_bytes(),
        document_id,
        access_level=access_level,
    )
    chunk_count += len(outcome["chunks"])
    vector_count += len(outcome["ids"])
    warnings.extend(f"{path.name}: {warning}" for warning in outcome["warnings"])
print(f"Indexed {len(files)} files -> {chunk_count} chunks -> {vector_count} Pinecone vectors")
for warning in warnings:
    print(f"WARNING: {warning}")
