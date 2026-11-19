
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):

    # API configuration
    openai_api_key: str = "key_vkV7imJ7OKJMek17"
    openai_model: str = "gpt-4o-mini"
    tavily_api_key: str = ""

    # Vector database
    chroma_path: str = str(PROJECT_ROOT / "data" / "chroma")
    collection_name: str = "it_support"

    # Embedding model
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"

    # Hybrid retrieval
    top_k: int = 8
    dense_candidate_k: int = 24
    sparse_candidate_k: int = 24
    rrf_constant: int = 60

    # Reranking
    rerank_top_k: int = 3
    rerank_batch_size: int = 32

    # Agent configuration
    min_relevant_docs: int = 2
    max_rewrites: int = 2
    max_regenerations: int = 2

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        extra="ignore"
    )


settings = Settings()

