import os
import dspy
import json
import uuid
from datetime import datetime
from typing import List, Dict


class FactExtractor(dspy.Module):
    class FactSignature(dspy.Signature):
        """
        Exctract atomic, structured memory facts from a user message.
        Handle both new facts and updates to existing facts.
        """

        user_msg = dspy.InputField(desc="The user's message in the conversation")
        existing_memories_context = dspy.InputField(
            desc="Optional: Existing relevant memories for resolving updates or references",
            prefix="Exisint Memories (if any):\n",
        )
        extracted_facts = dspy.OutputField(
            desc="""
            A JSON list of fact objects. Each object must have:
            - "content": clear, standalone statement of the fact
            - "type": either "new_fact" or "update"
            - "previous_value": (optional) the old fact being corrected,only if type is "update"
            """,
            prefix="Extraceted Facts (JSON list):",
        )

    def __init__(self):
        super().__init__()
        model = os.environ.get("LLM_MODEL", "openai/gpt-oss-120b")
        base_url = os.environ.get("BASE_URL", None)
        api_key = os.environ.get("API_KEY", None)
        self.lm = dspy.LM(model=model, base_url=base_url, api_key=api_key)
        dspy.settings.configure(lm=self.lm)
        self.extract = dspy.ChainOfThought(self.FactSignature)

    def forward(
        self, user_msg: str, existing_memories: List[Dict] = None
    ) -> List[Dict]:
        """
        Extract facts from user's message.
        """
        # Format existing memories for context
        context_str = ""
        if existing_memories:
            context_lines = [f"- {mem['content']}" for mem in existing_memories]
            context_str = "\n".join(context_lines)
        pred = self.extract(
            user_msg=user_msg, existing_memories_context=existing_memories
        )

        try:
            facts = json.loads(pred.extracted_facts)
            # Make sure the return from extractor is a list else cast into list
            if not isinstance(facts, list):
                facts = [facts]
        except Exception as e:
            print(f"Failed to parse DSPy output: {pred.extraced_facts}\nError:{str(e)}")
        enhanced_facts = []
        for fact in facts:
            enhanced_facts.append(
                {
                    "fact_id": f"f_{uuid.uuid4().hex[:8]}",
                    "content": fact.get("content", "").strip(),
                    "type": fact.get("type", "new_fact"),
                    "previous_value": fact.get("previous_value", None),
                    "extracted_from": "dynamic_turn",
                    "confidence": 1.0,
                    "timestamp": datetime.utcnow().isoformat() + "Z",
                }
            )

        return enhanced_facts
