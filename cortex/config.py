"""
Configuration manager for Cortex Memory Engine.
Zero-hardcoding defaults loaded cleanly from environment variables.
"""

import os
from pathlib import Path


class Config:
    VAULT_PATH: Path = Path(os.getenv("CORTEX_VAULT_PATH", "/app/vault"))
    CACHE_PATH: Path = Path(os.getenv("CORTEX_CACHE_PATH", "/app/cache/index.db"))
    
    # Ollama Local Embeddings
    OLLAMA_URL: str = os.getenv("CORTEX_OLLAMA_URL", "http://localhost:11434")
    EMBEDDING_MODEL: str = os.getenv("CORTEX_EMBEDDING_MODEL", "nomic-embed-text")
    EMBEDDING_DIM: int = int(os.getenv("CORTEX_EMBEDDING_DIM", "768"))
    ENABLE_VECTORS: bool = os.getenv("CORTEX_ENABLE_VECTORS", "true").lower() in ("1", "true", "yes")

    # Server settings
    HOST: str = os.getenv("CORTEX_HOST", "0.0.0.0")
    PORT: int = int(os.getenv("CORTEX_PORT", "8766"))
    
    # Retrieval settings
    DEFAULT_SEARCH_LIMIT: int = int(os.getenv("CORTEX_SEARCH_LIMIT", "5"))
    RRF_K: float = float(os.getenv("CORTEX_RRF_K", "60.0"))

    @classmethod
    def ensure_directories(cls):
        cls.VAULT_PATH.mkdir(parents=True, exist_ok=True)
        cls.CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
