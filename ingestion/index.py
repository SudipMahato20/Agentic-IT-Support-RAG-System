
from pathlib import Path
import hashlib

import chromadb
from sentence_transformers import SentenceTransformer

from ingestion.clean import clean_text
from ingestion.chunk import heading_chunks
from config.settings import settings


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def generate_document_id(source: str, content: str) -> str:
    """
    Generate a stable document ID using the relative source path
    and chunk content.
    """
    unique_text = f"{source}:{content}"

    return hashlib.sha256(
        unique_text.encode("utf-8")
    ).hexdigest()


def ingest_markdown(folder="knowledge"):

    knowledge_path = (PROJECT_ROOT / folder).resolve()

    if not knowledge_path.exists():
        raise FileNotFoundError(
            f"Knowledge folder not found: {knowledge_path}"
        )

    if not knowledge_path.is_dir():
        raise NotADirectoryError(
            f"Expected a directory: {knowledge_path}"
        )

    client = chromadb.PersistentClient(
        path=settings.chroma_path
    )

    collection = client.get_or_create_collection(
        settings.collection_name
    )

    embedder = SentenceTransformer(
        settings.embedding_model
    )

    ids = []
    docs = []
    metas = []

    seen_ids = set()

    markdown_files = sorted(
        knowledge_path.rglob("*.md")
    )

    for path in markdown_files:

        relative_path = path.relative_to(
            PROJECT_ROOT
        ).as_posix()

        raw = clean_text(
            path.read_text(encoding="utf-8")
        )

        metadata = {
            "source": relative_path,
            "title": path.stem,
            "owner": "IT Operations",
            "allowed_groups": "employees,it-support"
        }

        chunks = heading_chunks(raw, metadata)

        for chunk in chunks:

            doc_id = generate_document_id(
                relative_path,
                chunk.text
            )

            if doc_id in seen_ids:
                continue

            seen_ids.add(doc_id)

            ids.append(doc_id)
            docs.append(chunk.text)
            metas.append(metadata.copy())

    if docs:

        vectors = embedder.encode(
            docs,
            normalize_embeddings=True
        ).tolist()

        collection.upsert(
            ids=ids,
            documents=docs,
            metadatas=metas,
            embeddings=vectors
        )

    print("\n========== INGESTION SUMMARY ==========")
    print(f"Markdown files found: {len(markdown_files)}")
    print(f"Chunks indexed: {len(docs)}")
    print(f"Unique document IDs: {len(seen_ids)}")
    print(f"Collection: {settings.collection_name}")
    print("=======================================")


if __name__ == "__main__":
    ingest_markdown()
