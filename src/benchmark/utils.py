import json
from typing import Dict, List


def load_dataset():
    with open("./dataset/conversations.json", "r") as file:
        conversations = json.load(file)
    with open("./dataset/gold_memories.json", "r") as file:
        gold_memories = json.load(file)
    return conversations, gold_memories


# --- Evaluation Metrics ---
def calculate_extraction_f1(
    extracted_memories: List[Dict], gold_memories_for_conv: List[Dict]
) -> float:
    """Simple F1 based on content string match."""
    if not gold_memories_for_conv:
        return 1.0 if not extracted_memories else 0.0

    gold_contents = {gm["content"].strip().lower() for gm in gold_memories_for_conv}
    extracted_contents = {em["content"].strip().lower() for em in extracted_memories}

    tp = len(gold_contents & extracted_contents)
    fp = len(extracted_contents - gold_contents)
    fn = len(gold_contents - extracted_contents)

    # No 0 !(n/0)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (
        2 * (precision * recall) / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )

    return f1


def calculate_retrieval_p_at_k(
    retrieved_memories: List[Dict], gold_memories_for_query: List[Dict], k: int = 1
) -> float:
    """Precision@K: fraction of top-K retrieved memories that are in gold set."""
    if k == 0 or not retrieved_memories:
        return 0.0

    retrieved_ids = {
        mem["fact_id"] for mem in retrieved_memories[:k] if "fact_id" in mem
    }
    gold_ids = {mem["fact_id"] for mem in gold_memories_for_query}

    if not gold_ids:
        return 1.0 if not retrieved_ids else 0.0

    relevant_retrieved = retrieved_ids & gold_ids
    return len(relevant_retrieved) / len(retrieved_ids) if retrieved_ids else 0.0


def calculate_update_accuracy(
    retrieved_memories: List[Dict], gold_memories_for_query: List[Dict]
) -> bool:
    """For update scenarios, check if the latest (updated) fact was retrieved."""
    if not gold_memories_for_query or not retrieved_memories:
        return False

    # Check for update scenario
    is_update = any(
        "previous_value" in gm and gm["previous_value"]
        for gm in gold_memories_for_query
    )
    if not is_update:
        return True  # Not applicable

    retrieved_fact_id = (
        retrieved_memories[0].get("fact_id") if retrieved_memories else None
    )
    gold_fact_id = gold_memories_for_query[0][
        "fact_id"
    ]  # Gold should be the updated fact

    return retrieved_fact_id == gold_fact_id


def calculate_multi_hop_success(
    retrieved_memories: List[Dict], gold_memories_for_query: List[Dict], k: int = 3
) -> bool:
    """Check if ALL gold memories for multi-hop are retrieved within top-K."""
    if len(gold_memories_for_query) <= 1:
        return True  # Not multi-hop

    retrieved_ids = {
        mem["fact_id"] for mem in retrieved_memories[:k] if "fact_id" in mem
    }
    gold_ids = {mem["fact_id"] for mem in gold_memories_for_query}

    return gold_ids.issubset(retrieved_ids)
