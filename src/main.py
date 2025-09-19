from core import JSONMemoryStore

store = JSONMemoryStore()
fact_id = store.create("User works at OpenAI", confidence=0.95)
print("Created:", store.read(fact_id))
print(store.read(fact_id))
