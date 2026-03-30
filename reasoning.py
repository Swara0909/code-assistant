import numpy as np
from sklearn.preprocessing import normalize
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple


# -------------------------------------------------------
# TREE-OF-THOUGHT REASONING PATHS
# -------------------------------------------------------

REASONING_CHAINS = {
    "explain": [
        "Step 1 — Identify the core structure and purpose of the code.",
        "Step 2 — Trace the execution flow step by step.",
        "Step 3 — Summarize what it does in plain language with an example.",
    ],
    "fix": [
        "Step 1 — Identify the specific error: syntax, runtime, or logic.",
        "Step 2 — Check edge cases that could trigger the bug.",
        "Step 3 — Provide a minimal, correct fix with explanation.",
    ],
    "improve": [
        "Step 1 — Analyze time and space complexity (Big-O).",
        "Step 2 — Identify readability or maintainability issues.",
        "Step 3 — Suggest concrete, actionable improvements with code.",
    ],
    "write": [
        "Step 1 — Clarify the requirements and expected inputs/outputs.",
        "Step 2 — Choose the right data structures and algorithm.",
        "Step 3 — Write clean, well-commented code with edge case handling.",
    ],
    "general": [
        "Step 1 — Understand exactly what the user is asking.",
        "Step 2 — Identify the key concepts involved.",
        "Step 3 — Answer clearly with a concrete example.",
    ],
}

INTENT_KEYWORDS = {
    "explain": ["explain", "what does", "how does", "describe", "understand", "walk me through", "what is"],
    "fix":     ["fix", "error", "bug", "debug", "not working", "broken", "wrong", "fail", "exception", "crash"],
    "improve": ["optimize", "improve", "faster", "refactor", "clean", "better", "efficiency", "performance", "reduce"],
    "write":   ["write", "create", "generate", "implement", "make", "build", "code for"],
}


class TreeOfThoughtReasoner:
    """
    Detects user intent and builds a structured reasoning scaffold
    that guides the LLM toward a better, more structured answer.
    """

    def detect_intent(self, query: str) -> str:
        q = query.lower()
        for intent, keywords in INTENT_KEYWORDS.items():
            if any(kw in q for kw in keywords):
                return intent
        return "general"

    def build_prompt(
        self,
        query: str,
        code_snippet: str = "",
        memory_context: str = "",
    ) -> Tuple[str, str, List[str]]:
        """
        Returns (system_prompt, user_message, reasoning_steps).
        The system + user are passed to the LLM separately for clarity.
        """
        intent = self.detect_intent(query)
        steps = REASONING_CHAINS[intent]

        system = (
            "You are an expert AI Code Assistant. "
            "You help developers understand, debug, improve, and write code. "
            "Always reason step by step. Be precise, helpful, and concise. "
            "Format code blocks with triple backticks and the language name."
        )

        # Reasoning scaffold injected into the user turn
        reasoning_scaffold = "\n".join(f"[{s}]" for s in steps)

        user_parts = []

        if memory_context:
            user_parts.append(f"[Relevant conversation context]\n{memory_context}\n")

        user_parts.append(f"[User Question]\n{query}")

        if code_snippet.strip():
            user_parts.append(f"\n[Code to analyze]\n```\n{code_snippet.strip()}\n```")

        user_parts.append(
            f"\n[Reasoning approach — follow these steps]\n{reasoning_scaffold}\n\n"
            f"Now provide a complete, well-structured answer:"
        )

        user_message = "\n".join(user_parts)
        return system, user_message, steps


# -------------------------------------------------------
# SUBSPACE SEMANTIC MEMORY
# -------------------------------------------------------

@dataclass
class MemoryEntry:
    role: str          # "user" or "assistant"
    text: str
    sub_emb: np.ndarray   # projected, normalized embedding


class SubspaceMemory:
    """
    Stores chat history as projected subspace embeddings.
    Retrieves top-k most semantically relevant past turns
    using cosine similarity (all embeddings are L2-normalized).
    """

    def __init__(self, max_entries: int = 100):
        self.entries: List[MemoryEntry] = []
        self.max_entries = max_entries

    def add(self, role: str, text: str, sub_emb: np.ndarray):
        """Store a new memory entry."""
        entry = MemoryEntry(role=role, text=text, sub_emb=sub_emb)
        self.entries.append(entry)
        # Prune oldest if over limit
        if len(self.entries) > self.max_entries:
            self.entries = self.entries[-self.max_entries:]

    def retrieve(self, query_emb: np.ndarray, top_k: int = 3, min_score: float = 0.25) -> List[MemoryEntry]:
        """
        Return top_k entries most similar to query_emb.
        Both query_emb and stored embeddings must be L2-normalized.
        """
        if not self.entries:
            return []

        matrix = np.array([e.sub_emb for e in self.entries])  # (N, k)
        scores = matrix @ query_emb                            # cosine sim (normalized)

        top_idx = np.argsort(scores)[::-1][:top_k]
        return [
            self.entries[i]
            for i in top_idx
            if scores[i] >= min_score
        ]

    def format_context(self, entries: List[MemoryEntry], max_chars: int = 300) -> str:
        """Format retrieved entries as a readable context block."""
        if not entries:
            return ""
        lines = []
        for e in entries:
            truncated = e.text[:max_chars] + ("..." if len(e.text) > max_chars else "")
            lines.append(f"{e.role.capitalize()}: {truncated}")
        return "\n".join(lines)

    def clear(self):
        self.entries.clear()

    def __len__(self):
        return len(self.entries)
