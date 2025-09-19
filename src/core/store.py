import json
import uuid
import time

from json import JSONDecodeError
from typing import Optional, Dict, List


class JSONMemoryStore:
    """Memory retriever that works with JSON file.
    NOT USABLE FOR PRODUCTION ENV
    """

    def __init__(self, storage_file: str = "memory.json"):
        self.storage_file = storage_file
        try:
            with open(storage_file, "r") as f:
                self.memories = json.load(f)
        except (FileNotFoundError, JSONDecodeError):
            self.memories = {}

    def _save(self):
        with open(self.storage_file, "w") as f:
            json.dump(self.memories, f, indent=2)

    def create(
        self, content: str, confidence: float = 1.0, metadata: Optional[Dict] = None
    ):
        fact_id = str(uuid.uuid4())
        memory = {
            "fact_id": fact_id,
            "content": content,
            "timestamp": time.time(),
            "previous_value": None,
            "deleted": False,
            "metadata": metadata or {},
        }
        self.memories[fact_id] = memory
        self._save()
        return fact_id

    def read(self, fact_id: str) -> Optional[Dict]:
        memory = self.memories.get(fact_id)
        if memory and not memory.get("deleted", False):
            return memory
        return None

    def read_all(self, include_deleted: bool = False) -> List[Dict]:
        return [
            m
            for m in self.memories.values()
            if include_deleted or not m.get("deleted", False)
        ]

    def update(self, fact_id: str, new_content: str, confidence: float = 1.0) -> bool:
        if fact_id not in self.memories or self.memories[fact_id].get("deleted", False):
            return False
        old_content = self.memories[fact_id]["content"]
        self.memories[fact_id]["previous_value"] = old_content
        self.memories[fact_id]["content"] = new_content
        self.memories[fact_id]["confidence"] = confidence
        self.memories[fact_id]["timestamp"] = time.time()
        self._save()
        return True

    def delete(self, fact_id: str, hard: bool = False) -> bool:
        if fact_id not in self.memories:
            return False
        if hard:
            del self.memories[fact_id]
        else:
            self.memories[fact_id]["deleted"] = True
            self.memories[fact_id]["timestamp"] = time.time()
        self._save()
        return True
