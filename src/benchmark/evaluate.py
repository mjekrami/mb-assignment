import dspy
from .utils import (
    calculate_extraction_f1,
    calculate_multi_hop_success,
    calculate_retrieval_p_at_k,
    calculate_update_accuracy,
    load_dataset,
)
from core import FactExtractor, MemoryRetriever, JSONMemoryStore, EmbeddingRetriever
from dspy.teleprompt import BootstrapFewShot


# trainset = [
#     dspy.Example(
#         user_msg="My name is Alice and I work at OpenAI",
#         existing_memories_context="",
#         extracted_facts='[{"content": "User\'s name is Alice", "type": "new_fact"}, {"content": "User works at OpenAI", "type": "new_fact"}]',
#     ).with_inputs("user_msg", "existing_memories"),
#     dspy.Example(
#         user_msg="Actually, I just switched jobs to Anthropic",
#         existing_memories_context="- User works at OpenAI",
#         extracted_facts='[{"content": "User works at Anthropic", "type": "update", "previous_value": "User works at OpenAI"}]',
#     ).with_inputs("user_msg", "existing_memories"),
# ]


def main():
    print("🚀 Starting Evaluation with Pre-generated Dataset")

    # Initialize components
    extractor = FactExtractor()
    store = JSONMemoryStore("benchmark/memory_store.json")
    retriever = EmbeddingRetriever()

    # Clear store for fresh eval
    store.clear()
    retriever.memory_embeddings = {}

    # Load dataset
    conversations, gold_memories_dict = load_dataset()

    # Metrics
    metrics = {
        "extraction_f1": [],
        "retrieval_p1": [],
        "update_accuracy": [],
        "multi_hop_success@3": [],
        "scenario_types": [],
    }

    print(f"🧪 Evaluating {len(conversations)} conversations...")

    for conv in conversations:
        conv_id = conv["conversation_id"]
        turns = conv["turns"]
        gold_mems = gold_memories_dict.get(conv_id, [])

        # Classify scenario for analysis
        if any("previous_value" in gm and gm["previous_value"] for gm in gold_mems):
            scenario = "fact_update"
        elif len(gold_mems) > 1:
            scenario = "multi_hop"
        else:
            scenario = "simple_fact"

        metrics["scenario_types"].append(scenario)

        # Reset store per conversation (optional — for isolation)
        # store.clear()
        # retriever.memory_embeddings = {}

        # Process turns: extract and store memories from user turns BEFORE the final query
        for idx, turn in enumerate(turns):
            if turn["role"] != "user":
                continue

            # Stop before final query turn if it's a question
            if idx == len(turns) - 1 and "?" in turn["content"]:
                break

            # Extract memory
            existing_memories = store.get_all()  # optional context
            extracted = extractor.forward(turn["content"], existing_memories)

            # Store each extracted memory
            for mem in extracted:
                store.write(mem["fact_id"], mem)
                retriever.add_memory(mem["fact_id"], mem["content"])

        # Final turn is the query (assumed to be last user turn)
        query_turn = turns[-1]
        if query_turn["role"] != "user":
            print(f"⚠️ Warning: Last turn in {conv_id} is not user query. Skipping.")
            continue

        query_text = query_turn["content"]
        print(f"💬 Query ({conv_id}): {query_text}")

        # Retrieve top-3 memories
        retrieved = retriever.retrieve(query_text, store.memories, top_k=3)

        # Evaluate metrics
        f1 = calculate_extraction_f1(store.get_all(), gold_mems)
        p1 = calculate_retrieval_p_at_k(retrieved, gold_mems, k=1)
        update_acc = calculate_update_accuracy(retrieved, gold_mems)
        mh_success = calculate_multi_hop_success(retrieved, gold_mems, k=3)

        metrics["extraction_f1"].append(f1)
        metrics["retrieval_p1"].append(p1)
        metrics["update_accuracy"].append(update_acc)
        metrics["multi_hop_success@3"].append(mh_success)

        print(
            f"   ✅ Extraction F1: {f1:.2f}, P@1: {p1:.2f}, Update: {update_acc}, Multi-hop: {mh_success}"
        )

    # --- Aggregate Results ---
    total = len(metrics["extraction_f1"])
    avg_extraction_f1 = sum(metrics["extraction_f1"]) / total if total > 0 else 0.0
    avg_retrieval_p1 = sum(metrics["retrieval_p1"]) / total if total > 0 else 0.0
    update_count = sum(1 for s in metrics["scenario_types"] if s == "fact_update")
    update_acc_rate = (
        sum(metrics["update_accuracy"]) / update_count if update_count > 0 else 0.0
    )
    mh_count = sum(1 for s in metrics["scenario_types"] if s == "multi_hop")
    mh_success_rate = (
        sum(metrics["multi_hop_success@3"]) / mh_count if mh_count > 0 else 0.0
    )

    # --- Print & Save Results ---
    print("\n" + "=" * 60)
    print("📊 FINAL EVALUATION RESULTS")
    print("=" * 60)
    print(f"Total Conversations Evaluated: {total}")
    print(f"Average Extraction F1-Score:     {avg_extraction_f1:.1%}")
    print(f"Average Retrieval Precision@1:   {avg_retrieval_p1:.1%}")
    print(f"Update Accuracy (n={update_count}): {update_acc_rate:.1%}")
    print(f"Multi-hop Success@3 (n={mh_count}): {mh_success_rate:.1%}")

    # Save detailed results
    results = {
        "summary": {
            "total_conversations": total,
            "avg_extraction_f1": avg_extraction_f1,
            "avg_retrieval_p1": avg_retrieval_p1,
            "update_accuracy": update_acc_rate,
            "multi_hop_success@3": mh_success_rate,
        },
        "per_conversation": [],
    }

    for i, conv in enumerate(conversations):
        results["per_conversation"].append(
            {
                "conversation_id": conv["conversation_id"],
                "scenario": metrics["scenario_types"][i],
                "extraction_f1": metrics["extraction_f1"][i],
                "retrieval_p1": metrics["retrieval_p1"][i],
                "update_accuracy": metrics["update_accuracy"][i],
                "multi_hop_success@3": metrics["multi_hop_success@3"][i],
            }
        )

    with open("benchmark/evaluation_results.json", "w") as f:
        json.dump(results, f, indent=2)

    print("\n✅ Results saved to benchmark/evaluation_results.json")

    # Optional: Generate simple plot
    try:
        import matplotlib.pyplot as plt

        plt.figure(figsize=(10, 6))
        plt.bar(
            ["Extraction F1", "Retrieval P@1", "Update Accuracy", "Multi-hop@3"],
            [avg_extraction_f1, avg_retrieval_p1, update_acc_rate, mh_success_rate],
            color=["#4CAF50", "#2196F3", "#FF9800", "#9C27B0"],
        )
        plt.title("Memory Bridge System Performance")
        plt.ylabel("Score")
        plt.ylim(0, 1)
        plt.grid(axis="y", linestyle="--", alpha=0.7)
        plt.savefig("benchmark/performance_summary.png")
        print("📈 Performance plot saved to benchmark/performance_summary.png")
    except ImportError:
        print("⚠️ matplotlib not installed. Skipping plot.")


if __name__ == "__main__":
    main()
