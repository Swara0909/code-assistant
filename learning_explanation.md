# 📚 Learning Explanation — AI Code Assistant with Code Subspace Projection

## What We Built & Why

This project builds an AI-powered code assistant that uses a novel technique called **Code Subspace Projection (CSP)** instead of traditional RAG (Retrieval-Augmented Generation).

---

## 1. The Problem with Generic LLM Embeddings

When a language model encodes text, it creates a **high-dimensional vector** (384-768 dimensions) that captures:
- Grammar and syntax (important for code)
- Tone and sentiment (irrelevant for code)
- Topic/domain semantics (partially useful)
- Cultural references (irrelevant for code)
- Code-specific patterns (what we actually want)

For code tasks, roughly **2/3 of dimensions carry irrelevant "natural language noise"**.

---

## 2. Code Subspace Projection — The Solution

### Intuition
Think of it like noise-cancelling headphones: instead of processing all frequencies, we filter down to just the ones that matter.

### How It Works

**Step 1: Collect code samples** (our "code corpus")
```python
corpus = [
    "def function(args): return value",
    "class MyClass: def __init__(self): pass",
    "SELECT id FROM users WHERE active = 1",
    # ... 20+ code patterns
]
```

**Step 2: Embed them with sentence-transformers**
```python
encoder = SentenceTransformer("all-MiniLM-L6-v2")
embeddings = encoder.encode(corpus)  # shape: (N, 384)
```

**Step 3: Run PCA to find code-specific dimensions**
```python
pca = PCA(n_components=128)
pca.fit(embeddings)
P = pca.components_.T  # shape: (384, 128)
# P captures directions of maximum variance in CODE space
```

**Step 4: Project any new embedding**
```python
h_code = embedding @ P   # 384-dim → 128-dim
```

### Mathematical Meaning of P
The columns of P are **eigenvectors** of the code embedding covariance matrix. They represent the **principal axes of variation** in code representations — i.e., the dimensions most informative for code tasks.

---

## 3. Tree-of-Thought Reasoning

Instead of sending a query directly to Claude, we first classify intent and build a structured reasoning chain:

```
User: "Fix this bug"
         │
         ▼
   Intent: "fix"
         │
         ▼
   Reasoning Chain:
     1. Identify errors (syntax/runtime/logic)
     2. Check edge cases (None, empty, overflow)
     3. Propose minimal fix with explanation
         │
         ▼
   Claude gets enriched system prompt with this chain
```

**Why this helps:** Claude produces more systematic, complete answers when given an explicit reasoning structure.

---

## 4. Semantic Memory in Subspace

The chat history uses semantic search, but **in the code subspace**:

```python
# Store each message as subspace vector
history_embeddings.append(message @ P)  # (128,)

# Retrieve relevant context
scores = history_matrix @ query_sub      # (N,) cosine similarities
top_k = argsort(scores)[-3:]             # 3 most relevant messages
```

**Advantage:** Searching in 128-dim is 3x faster than 384-dim, and irrelevant "chit-chat" messages don't pollute code-related retrieval.

---

## 5. The Full Pipeline

```
User Query + Code Snippet
        │
        ▼
1. Encode: all-MiniLM-L6-v2 → (384,)
        │
        ▼
2. Project: embedding @ P → (128,)
        │
     ┌──┴──┐
     │     │
     ▼     ▼
3. Retrieve    4. ToT Reasoning
   from            Intent classify
   history          → chain build
     │                    │
     └────────┬───────────┘
              │
              ▼
5. Build enriched prompt:
   context + chain + query + code
              │
              ▼
6. Claude API → Response
              │
              ▼
7. Store response in subspace memory
```

---

## 6. Why 3-5x Computation Reduction?

| Operation | Full (384-dim) | Subspace (128-dim) | Ratio |
|-----------|---------------|---------------------|-------|
| Vector size | 384 floats | 128 floats | 3x |
| Dot product | 384 multiply-adds | 128 multiply-adds | 3x |
| Matrix search (1K) | 384K operations | 128K operations | 3x |
| Memory storage | 1.5KB/vector | 0.5KB/vector | 3x |

**Important caveat:** The Claude API call itself is the bottleneck for end-to-end latency. The subspace benefit is most dramatic for:
- Local LLM inference (llama.cpp, vLLM)
- Large-scale retrieval (millions of vectors)
- Real-time embedding serving

---

## 7. Key Concepts Learned

### PCA for Subspace Learning
PCA finds directions of maximum variance. Applied to code embeddings, it finds dimensions where code representations vary most — these are the "code-informative" dimensions.

### Johnson-Lindenstrauss Lemma
Random projections can preserve distances. PCA-based projection is even better because it's **optimized** for the data distribution.

### Sentence Transformers
Pre-trained models that map text to semantically meaningful vectors. `all-MiniLM-L6-v2` is small (80MB) but powerful enough for our subspace learning.

### Anthropic Claude API
`claude-sonnet-4-20250514` is the model used. The system prompt carries our ToT reasoning chain, and user content carries the semantic context.

---

## 8. Extensions & Future Work

1. **LoRA-style learned projection** — Train P as a learnable matrix on code QA datasets
2. **Hierarchical subspaces** — Different subspaces for Python, SQL, JS etc.
3. **FAISS integration** — For production-scale vector search (millions of messages)
4. **Local LLM backend** — Replace Claude API with CodeLlama for fully offline operation
5. **Adaptive subspace** — Update P online as user's code domain becomes clearer

---

*This document explains the core concepts behind Code Subspace Projection and how they come together in the AI Code Assistant.*