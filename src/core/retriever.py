import os
import numpy as np
from typing import List, Dict, Tuple
from openai import OpenAI
from .store import JSONMemoryStore


class MemoryRetriever:
    def __init__(self, store: JSONMemoryStore, api_key: str, model: str):
        api_key = os.environ.get("API_KEY", None)
        base_url = os.environ.get(
            "BASE_URL", "https://llm.internal.memorybridgeai.com/v1"
        )
        self.model = os.environ.get("MODEL", model)
        self.store = store
        self.client = OpenAI(api_key=api_key, base_url=base_url)

    def _get_embedding(self, text: str) -> np.ndarray:
        response = self.client.embeddings.create(input=text, model=self.model)
        return np.array(response.data[0].embedding, dtype=np.float32)

    def retrieve(self, query: str, top_k: int = 3) -> List[Tuple[Dict, float]]:
        query_emb = self._get_embedding(query)
        memories = self.store.read_all()
        if not memories:
            return []
        results = []
        for mem in memories:
            if "embedding" not in mem:
                mem["embedding"] = self._get_embedding(mem["content"]).tolist()
                self.store.memories[mem["fact_id"]] = mem
                self.store._save()

            mem_emb = np.array(mem["embedding"], dtype=np.float32)
            sim = np.dot(query_emb, mem_emb) / (
                np.linalg.norm(query_emb) * np.linalg.norm(mem_emb)
            )
            results.append((mem, float(sim)))

        results.sort(key=lambda x: x[1], reverse=True)
        return results[:top_k]
