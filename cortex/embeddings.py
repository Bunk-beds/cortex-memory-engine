"""
Embeddings Client & Vector Math for Cortex.
Zero-cost local embeddings via Ollama nomic-embed-text.
"""

import json
import math
import struct
import urllib.error
import urllib.request
from typing import List, Optional

try:
    import httpx
except ImportError:
    httpx = None


def cosine_similarity(v1: List[float], v2: List[float]) -> float:
    """Compute cosine similarity between two float vectors."""
    if not v1 or not v2 or len(v1) != len(v2):
        return 0.0
    dot = 0.0
    norm1 = 0.0
    norm2 = 0.0
    for a, b in zip(v1, v2):
        dot += a * b
        norm1 += a * a
        norm2 += b * b
    if norm1 <= 0.0 or norm2 <= 0.0:
        return 0.0
    return dot / (math.sqrt(norm1) * math.sqrt(norm2))


def serialize_vector(vector: List[float]) -> bytes:
    """Pack float vector into binary bytes."""
    return struct.pack(f"{len(vector)}f", *vector)


def deserialize_vector(blob: bytes) -> List[float]:
    """Unpack binary bytes into float vector."""
    if not blob:
        return []
    count = len(blob) // 4
    return list(struct.unpack(f"{count}f", blob))


class EmbeddingsClient:
    def __init__(self, ollama_url: str = "http://localhost:11434", model: str = "nomic-embed-text"):
        self.ollama_url = ollama_url.rstrip("/")
        self.model = model
        self._httpx_client = httpx.Client(timeout=10.0) if httpx else None

    def is_available(self) -> bool:
        url = f"{self.ollama_url}/api/tags"
        if self._httpx_client:
            try:
                resp = self._httpx_client.get(url, timeout=2.0)
                return resp.status_code == 200
            except Exception:
                return False
        else:
            try:
                req = urllib.request.Request(url, method="GET")
                with urllib.request.urlopen(req, timeout=2.0) as resp:
                    return resp.status == 200
            except Exception:
                return False

    def embed_text(self, text: str) -> Optional[List[float]]:
        if not text or not text.strip():
            return None
        snippet = text.strip()[:2048]
        url = f"{self.ollama_url}/api/embeddings"
        payload = json.dumps({"model": self.model, "prompt": snippet}).encode("utf-8")

        if self._httpx_client:
            try:
                resp = self._httpx_client.post(
                    url,
                    json={"model": self.model, "prompt": snippet},
                )
                if resp.status_code == 200:
                    return resp.json().get("embedding")
            except Exception:
                pass
        else:
            try:
                req = urllib.request.Request(
                    url,
                    data=payload,
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=10.0) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                    return data.get("embedding")
            except Exception:
                pass
        return None
