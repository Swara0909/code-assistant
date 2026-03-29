"""
core/reasoning.py — Tree-of-Thought Reasoning & Subspace Memory
"""
import numpy as np
import time
from dataclasses import dataclass, field
from typing import List, Dict, Optional
from sklearn.preprocessing import normalize


# ─────────────────────────────────────────
# Tree-of-Thought Reasoner
# ─────────────────────────────────────────

THOUGHT_CHAINS = {
    "explain": [
        "Identify the programming language, paradigm, and structure",
        "Trace data flow, control flow, and key operations",
        "Summarize the purpose, output, and use cases clearly",
    ],
    "fix": [
        "Identify all syntax, runtime, and logic errors",
        "Check edge cases: empty input, None, overflow, off-by-one",
        "Propose the minimal correct fix with a clear explanation",
    ],
    "improve": [
        "Analyze time complexity (Big-O) and space complexity",
        "Check readability: naming, structure, Pythonic conventions",
        "Suggest concrete improvements with before/after code",
    ],
    "general": [
        "Understand exactly what the user is asking",
        "Identify relevant concepts, algorithms, and best practices",
        "Formulate a clear answer with examples and code blocks",
    ],
}

INTENT_KEYWORDS = {
    "explain": ["explain", "what does", "how does", "describe", "what is", "tell me about"],
    "fix":     ["fix", "bug", "error", "wrong", "broken", "issue", "fail", "crash", "exception"],
    "improve": ["improve", "optimize", "better", "faster", "refactor", "clean", "efficient"],
}

LANGUAGE_SIGNALS = {
    "Python":     ["def ", "import ", "elif ", ":"],
    "JavaScript": ["function", "=>", "const ", "let ", "var "],
    "Java":       ["public class", "void ", "System.out"],
    "C/C++":      ["#include", "int main", "cout", "->"],
    "SQL":        ["SELECT", "FROM", "WHERE", "INSERT", "UPDATE"],
    "TypeScript": ["interface ", ": string", ": number", ": boolean"],
    "Rust":       ["fn ", "let mut", "impl ", "->"],
    "Go":         ["func ", "package main", ":="],
}


class TreeOfThoughtReasoner:
    """
    Generates 3 reasoning paths in code subspace.
    Classifies intent, detects language, builds ToT chain.
    """

    def classify_intent(self, query: str) -> str:
        q = query.lower()
        for intent, keywords in INTENT_KEYWORDS.items():
            if any(k in q for k in keywords):
                return intent
        return "general"

    def detect_language(self, code: str) -> str:
        if not code.strip():
            return "unknown"
        for lang, signals in LANGUAGE_SIGNALS.items():
            if any(s in code for s in signals):
                return lang
        return "Code"

    def generate(self, query: str, code: str = "") -> Dict:
        intent = self.classify_intent(query)
        language = self.detect_language(code)
        chain = THOUGHT_CHAINS[intent]

        system_addon = (
            f"\n[Tree-of-Thought Reasoning — {intent.upper()}]\n"
            + "\n".join(f"  {i+1}. {s}" for i, s in enumerate(chain))
            + "\n\nFollow this reasoning chain. Be concise, technical, "
              "use code blocks with language tags.\n"
        )
        return {
            "intent": intent,
            "language": language,
            "chain": chain,
            "system_addon": system_addon,
        }


# ─────────────────────────────────────────
# Subspace Memory
# ─────────────────────────────────────────

@dataclass
class Message:
    role: str
    content: str
    sub_embedding: Optional[np.ndarray] = None
    timestamp: float = field(default_factory=time.time)


class SubspaceMemory:
    """
    Conversation memory with semantic search in 128-dim code subspace.
    Combines RECENT (temporal) + RELEVANT (semantic) retrieval.
    """

    def __init__(self, projector, max_size: int = 100):
        self.projector = projector
        self.max_size = max_size
        self.messages: List[Message] = []
        self._emb_matrix: Optional[np.ndarray] = None

    def add(self, role: str, content: str):
        sub = self.projector.encode_and_project(content[:500])
        msg = Message(role=role, content=content, sub_embedding=sub)
        self.messages.append(msg)

        if self._emb_matrix is None:
            self._emb_matrix = sub.reshape(1, -1)
        else:
            self._emb_matrix = np.vstack([self._emb_matrix, sub])

        if len(self.messages) > self.max_size:
            self.messages = self.messages[-self.max_size:]
            self._emb_matrix = self._emb_matrix[-self.max_size:]

    def retrieve(self, query: str, top_k: int = 3, threshold: float = 0.3) -> List[Message]:
        if not self.messages or self._emb_matrix is None:
            return []
        q_sub = self.projector.encode_and_project(query)
        scores = self._emb_matrix @ q_sub
        top_idx = np.argsort(scores)[::-1][:top_k]
        return [self.messages[i] for i in top_idx if scores[i] > threshold]

    def recent(self, n: int = 6) -> List[Message]:
        return self.messages[-n:]

    def build_context(self, query: str, top_k: int = 2) -> str:
        recent = self.recent(4)
        relevant = self.retrieve(query, top_k=top_k)
        seen, combined = set(), []
        for m in recent + relevant:
            key = m.content[:60]
            if key not in seen:
                seen.add(key)
                combined.append(m)
        if not combined:
            return ""
        lines = ["[Conversation Context — Subspace Memory]\n"]
        for m in combined[-5:]:
            lines.append(f"{m.role.upper()}: {m.content[:300]}")
        return "\n".join(lines) + "\n\n"

    def __len__(self):
        return len(self.messages)