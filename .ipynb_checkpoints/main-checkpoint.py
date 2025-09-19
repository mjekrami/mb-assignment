from sentence_transformers.cross_encoder import CrossEncoder
from typing import List
import dspy
from dspy import Signature

conversations = [
    {
        "conversation_id": "001",
        "turns": [
            {"role": "user", "content": "My name is Alice and I work at OpenAI"},
            {"role": "assistant", "content": "Nice to meet you, Alice"},
            {"role": "user", "content": "Actually, I just switched jobs to Antrhopic"},
        ],
    }
]


class FactExctractor(Signature):
    """Extract facts from user's query"""

    user_msg: str = dspy.InputField()
    facts: List[str] = dspy.OutputField(
        desc="A single/multiple facts extracted to user's message. The response should be like 'The user <verb> <fact>'"
    )


fact_extractor = dspy.ChainOfThought(FactExctractor)
lm = dspy.LM(
    model="openai/gpt-oss-120b",
    temperature=0.0,
    api_key="sk-wAiQ5qZlu7X7L2sNRNBBbA",
    api_base="https://chatapi.akash.network/api/v1",
)
dspy.configure(lm=lm)


def extract_facts(conversations: list):
    result = []
    for convo in conversations:
        for turn in convo["turns"]:
            if turn["role"] == "user":
                res = fact_extractor(user_msg=turn["content"])
                result.append(res)
    return result


res = fact_extractor(user_msg="Actually i just switched jobs to Antrhopic")

cross_encoder = CrossEncoder(
    model_name_or_path="cross-encoder/ms-marco-MiniLM-L6-v2",
    device="cpu",
)
scores = cross_encoder.predict([res.facts, ["The user works at OpenAI"]])
print(scores)
