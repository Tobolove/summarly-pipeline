#!/usr/bin/env python3
"""
Embedding Service fuer die Meeting Pipeline

Verwendet Blacky API (Ollama auf Supercomputer mit Cloudflare Access)
fuer hochqualitative 4096-dim Embeddings mit nomic-embed-text.

Konfiguration via .env:
    API_URL=https://blacky.knowledge-base.ch/api
    CF_ACCESS_CLIENT_ID=...
    CF_ACCESS_CLIENT_SECRET=...
    EMBEDDING_MODEL=nomic-embed-text:latest
    VECTOR_SIZE=4096
"""

import hashlib
import json
import os
from pathlib import Path
from typing import Optional
import numpy as np
import requests

# Lade .env Konfiguration
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass  # dotenv optional

# Konfiguration aus .env
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "nomic-embed-text:latest")
VECTOR_SIZE = int(os.getenv("VECTOR_SIZE", "4096"))

# Blacky API (Ollama auf Supercomputer mit Cloudflare Access)
API_URL = os.getenv("API_URL", "https://blacky.knowledge-base.ch/api")
CF_ACCESS_CLIENT_ID = os.getenv("CF_ACCESS_CLIENT_ID", "99806fcd4ea42e6b0970d3f41bf77bfb.access")
CF_ACCESS_CLIENT_SECRET = os.getenv("CF_ACCESS_CLIENT_SECRET", "1deb5d457c79f3c78b71af4127511b5e3608b869e43b43e36431df8527da6425")


class BlackyEmbeddingService:
    """
    Embedding Service mit Blacky API (Ollama auf Supercomputer).
    Verwendet nomic-embed-text fuer 4096-dim Embeddings.
    """

    def __init__(self, model: str = None, api_url: str = None,
                 vector_size: int = None, cache_dir: Optional[str] = None):
        """
        Initialisiert den Blacky Embedding Service.

        Args:
            model: Embedding-Modellname (default: aus .env)
            api_url: API URL (default: aus .env)
            vector_size: Embedding-Dimension (default: aus .env)
            cache_dir: Verzeichnis fuer Embedding-Cache
        """
        self.model = model or EMBEDDING_MODEL
        self.api_url = (api_url or API_URL).rstrip('/')
        self.dimension = vector_size or VECTOR_SIZE
        self._cache = {}
        self.cache_dir = Path(cache_dir) if cache_dir else None

        # CF Access Headers
        self.headers = {
            "Content-Type": "application/json",
            "CF-Access-Client-Id": CF_ACCESS_CLIENT_ID,
            "CF-Access-Client-Secret": CF_ACCESS_CLIENT_SECRET
        }

        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            self._load_cache()

        print(f"[OK] Blacky Embedding Service initialisiert")
        print(f"     Modell: {self.model}")
        print(f"     Dimension: {self.dimension}")
        print(f"     API: {self.api_url}")

    def _load_cache(self):
        """Laedt Embeddings aus dem Cache."""
        if self.cache_dir:
            cache_file = self.cache_dir / "embedding_cache.json"
            if cache_file.exists():
                try:
                    with open(cache_file, 'r') as f:
                        self._cache = json.load(f)
                    print(f"[INFO] {len(self._cache)} Embeddings aus Cache geladen")
                except Exception:
                    self._cache = {}

    def _save_cache(self):
        """Speichert Embeddings in den Cache."""
        if self.cache_dir:
            cache_file = self.cache_dir / "embedding_cache.json"
            with open(cache_file, 'w') as f:
                json.dump(self._cache, f)

    def _get_cache_key(self, text: str) -> str:
        """Generiert einen Cache-Key fuer einen Text."""
        return hashlib.md5(f"{self.model}:{text}".encode()).hexdigest()

    def embed(self, text: str, use_cache: bool = True) -> list[float]:
        """
        Generiert ein Embedding fuer einen Text via Blacky API.

        Args:
            text: Der zu embeddierende Text
            use_cache: Ob der Cache verwendet werden soll

        Returns:
            Liste von Floats (Embedding-Vektor)
        """
        if not text.strip():
            return [0.0] * self.dimension

        # Cache pruefen
        cache_key = self._get_cache_key(text)
        if use_cache and cache_key in self._cache:
            return self._cache[cache_key]

        # Embedding via Blacky API generieren (Ollama-kompatibel)
        try:
            response = requests.post(
                f"{self.api_url}/embeddings",
                headers=self.headers,
                json={
                    "model": self.model,
                    "prompt": text
                },
                timeout=60
            )
            response.raise_for_status()
            embedding = response.json().get("embedding", [])

            if len(embedding) != self.dimension:
                print(f"[INFO] Embedding-Dimension: {len(embedding)}")
                self.dimension = len(embedding)

        except requests.RequestException as e:
            print(f"[WARN] Blacky Embedding fehlgeschlagen: {e}")
            embedding = self._fallback_embed(text)

        # Cache aktualisieren
        if use_cache:
            self._cache[cache_key] = embedding
            if len(self._cache) % 100 == 0:
                self._save_cache()

        return embedding

    def embed_batch(self, texts: list[str], use_cache: bool = True,
                    show_progress: bool = True) -> list[list[float]]:
        """
        Generiert Embeddings fuer mehrere Texte.

        Args:
            texts: Liste von Texten
            use_cache: Ob der Cache verwendet werden soll
            show_progress: Fortschritt anzeigen

        Returns:
            Liste von Embedding-Vektoren
        """
        embeddings = []

        for i, text in enumerate(texts):
            if show_progress and i % 10 == 0:
                print(f"[INFO] Embedding {i+1}/{len(texts)}...", end='\r')
            embeddings.append(self.embed(text, use_cache))

        if show_progress:
            print(f"[OK] {len(texts)} Embeddings generiert" + " " * 20)

        self._save_cache()
        return embeddings

    def _fallback_embed(self, text: str) -> list[float]:
        """Fallback-Embedding basierend auf Text-Hash."""
        import random
        seed = int(hashlib.md5(text.encode()).hexdigest()[:8], 16)
        random.seed(seed)
        return [random.random() for _ in range(self.dimension)]

    def similarity(self, embedding1: list[float], embedding2: list[float]) -> float:
        """Berechnet die Kosinus-Aehnlichkeit zwischen zwei Embeddings."""
        a = np.array(embedding1)
        b = np.array(embedding2)
        return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

    def get_dimension(self) -> int:
        """Gibt die Embedding-Dimension zurueck."""
        return self.dimension


class QdrantEmbeddingClient:
    """
    Qdrant-Client mit Blacky Embedding-Service.
    """

    def __init__(self, qdrant_url: str = None, collection: str = None,
                 embedding_service: BlackyEmbeddingService = None):
        """
        Initialisiert den Client.

        Args:
            qdrant_url: URL des Qdrant-Servers
            collection: Name der Collection
            embedding_service: Optionaler Embedding-Service (sonst neu erstellt)
        """
        self.url = (qdrant_url or os.getenv("QDRANT_URL", "http://localhost:6333")).rstrip('/')
        self.collection = collection or os.getenv("QDRANT_COLLECTION", "meeting_transcripts")
        self.embedding_service = embedding_service or BlackyEmbeddingService()

        self._ensure_collection()

    def _ensure_collection(self):
        """Stellt sicher dass die Collection existiert."""
        try:
            response = requests.get(f"{self.url}/collections/{self.collection}")
            if response.status_code == 404:
                self._create_collection()
            elif response.status_code == 200:
                print(f"[OK] Collection '{self.collection}' existiert")
        except requests.RequestException as e:
            print(f"[WARN] Qdrant nicht erreichbar: {e}")
            print(f"       Starte mit: docker-compose up -d")

    def _create_collection(self):
        """Erstellt eine neue Collection mit korrekter Dimension."""
        payload = {
            "vectors": {
                "size": self.embedding_service.get_dimension(),
                "distance": "Cosine"
            }
        }
        try:
            response = requests.put(
                f"{self.url}/collections/{self.collection}",
                json=payload
            )
            response.raise_for_status()
            print(f"[OK] Collection '{self.collection}' erstellt "
                  f"(Dimension: {self.embedding_service.get_dimension()})")
        except requests.RequestException as e:
            print(f"[WARN] Collection konnte nicht erstellt werden: {e}")

    def upsert(self, id: str, text: str, payload: dict):
        """Speichert einen Eintrag mit automatischem Embedding."""
        embedding = self.embedding_service.embed(text)

        # Convert string ID to integer hash (Qdrant requires int or UUID)
        int_id = int(hashlib.md5(str(id).encode()).hexdigest()[:15], 16)

        point = {
            "id": int_id,
            "vector": embedding,
            "payload": {**payload, "original_id": id}
        }

        try:
            response = requests.put(
                f"{self.url}/collections/{self.collection}/points",
                json={"points": [point]}
            )
            response.raise_for_status()
        except requests.RequestException as e:
            print(f"[WARN] Upsert fehlgeschlagen: {e}")

    def upsert_batch(self, items: list[dict]):
        """
        Batch-Upsert mehrerer Eintraege.

        Args:
            items: Liste von {"id": str, "text": str, "payload": dict}
        """
        points = []
        for item in items:
            embedding = self.embedding_service.embed(item["text"])
            int_id = int(hashlib.md5(str(item["id"]).encode()).hexdigest()[:15], 16)
            points.append({
                "id": int_id,
                "vector": embedding,
                "payload": {**item["payload"], "original_id": item["id"]}
            })

        try:
            response = requests.put(
                f"{self.url}/collections/{self.collection}/points",
                json={"points": points}
            )
            response.raise_for_status()
            print(f"[OK] {len(points)} Punkte gespeichert")
        except requests.RequestException as e:
            print(f"[WARN] Batch-Upsert fehlgeschlagen: {e}")

    def search(self, query: str, limit: int = 5, filter_dict: dict = None) -> list[dict]:
        """Semantische Suche."""
        embedding = self.embedding_service.embed(query)

        search_params = {
            "vector": embedding,
            "limit": limit,
            "with_payload": True
        }

        if filter_dict:
            search_params["filter"] = filter_dict

        try:
            response = requests.post(
                f"{self.url}/collections/{self.collection}/points/search",
                json=search_params
            )
            response.raise_for_status()
            return response.json().get("result", [])
        except requests.RequestException as e:
            print(f"[WARN] Suche fehlgeschlagen: {e}")
            return []

    def delete_collection(self):
        """Loescht die Collection."""
        try:
            response = requests.delete(f"{self.url}/collections/{self.collection}")
            response.raise_for_status()
            print(f"[OK] Collection '{self.collection}' geloescht")
        except requests.RequestException as e:
            print(f"[WARN] Loeschen fehlgeschlagen: {e}")


# Aliases fuer Kompatibilitaet
EmbeddingService = BlackyEmbeddingService
OllamaEmbeddingService = BlackyEmbeddingService


def main():
    """CLI fuer Tests."""
    import argparse

    parser = argparse.ArgumentParser(description="Blacky Embedding Service Test")
    parser.add_argument("--text", type=str,
                       default="SGOP ist die Smart Grid Operation Platform von VIVAVIS.",
                       help="Text zum Embedden")
    parser.add_argument("--compare", type=str,
                       help="Zweiter Text fuer Aehnlichkeitsvergleich")
    parser.add_argument("--test-qdrant", action="store_true",
                       help="Teste Qdrant-Verbindung")

    args = parser.parse_args()

    print(f"\n=== Blacky Embedding Service Test ===")
    print(f"API: {API_URL}")
    print(f"Modell: {EMBEDDING_MODEL}")
    print(f"Dimension: {VECTOR_SIZE}")

    # Service initialisieren
    service = BlackyEmbeddingService()

    # Embedding generieren
    print(f"\nText: {args.text}")
    embedding = service.embed(args.text)
    print(f"Dimension: {len(embedding)}")
    print(f"Embedding (erste 5 Werte): {[f'{v:.4f}' for v in embedding[:5]]}")

    # Optional: Aehnlichkeit berechnen
    if args.compare:
        print(f"\nVergleichstext: {args.compare}")
        embedding2 = service.embed(args.compare)
        similarity = service.similarity(embedding, embedding2)
        print(f"Kosinus-Aehnlichkeit: {similarity:.4f}")

    # Optional: Qdrant testen
    if args.test_qdrant:
        print("\n=== Qdrant Test ===")
        client = QdrantEmbeddingClient(embedding_service=service)
        client.upsert("test_1", args.text, {"source": "cli_test"})
        results = client.search(args.text, limit=1)
        if results:
            print(f"[OK] Suche erfolgreich - Score: {results[0]['score']:.4f}")


if __name__ == "__main__":
    main()
