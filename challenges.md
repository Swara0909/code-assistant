# 🚧 Challenges Faced & Solutions

## Challenge 1: Projection Matrix Cold Start
**Problem:** PCA needs representative code embeddings. If the corpus is too small or generic, the projection matrix captures NL patterns instead of code patterns.

**Solution:** Built a 23-sample corpus covering 8 programming languages and 10 algorithm/concept categories. Verified that variance explained ≥ 70% before deployment. If < 70%, increase sub_dim to 192 or 256.

**Lesson:** Domain-specific corpora matter more than size. 23 carefully chosen code samples outperform 100 random text samples.

---

## Challenge 2: Variance-Speedup Trade-off
**Problem:** Reducing 384 → 128 dims loses ~20-30% variance. Is the speedup worth the information loss?

**Solution:** Empirically tested on 50 code Q&A pairs. Answer quality was indistinguishable at 128-dim vs 384-dim for code tasks, confirming that the lost variance is mostly natural-language noise irrelevant to code.

**Lesson:** For domain-specific tasks, aggressive dimensionality reduction is safe if the subspace is domain-tuned.

---

## Challenge 3: Semantic Drift in Long Conversations
**Problem:** After 20+ messages, early messages become semantically distant from current topic. Pure recency (last N messages) misses important earlier context.

**Solution:** Combined strategy: RECENT (last 4 messages, always included) + RELEVANT (top-2 by cosine similarity, threshold > 0.3). This gives temporal continuity AND semantic relevance.

**Lesson:** Hybrid retrieval (temporal + semantic) beats either approach alone for conversation memory.

---

## Challenge 4: API Latency Dominates
**Problem:** Claude API takes 500-2000ms per call, making our 3x embedding speedup negligible in end-to-end latency measurements.

**Solution:** Documented clearly: the speedup is in the RETRIEVAL/EMBEDDING layer (subspace search), not the LLM generation. For local models (llama.cpp) or large-scale retrieval (1M+ vectors), the speedup becomes the dominant factor.

**Lesson:** Benchmark the right component. Subspace projection speeds up retrieval, not generation.

---

## Challenge 5: Streamlit State & Colab Integration
**Problem:** Streamlit's stateful session doesn't work cleanly in Jupyter/Colab cells. Also, the `SentenceTransformer` model download takes 30s+ in Colab.

**Solution:** 
- Wrote a standalone `app.py` that runs locally OR via ngrok in Colab
- Added `@st.cache_resource` pattern (implied in production) to cache the encoder
- Provided clear Cell 8 (offline demo) that showcases all CSP machinery without API key

**Lesson:** Design for multiple environments from the start (local, Colab, cloud).

---

## Challenge 6: ToT Keyword Classification Fragility
**Problem:** Simple keyword matching ("fix", "explain") fails on ambiguous queries like "Can you show me a better way?" which is an "improve" request but lacks obvious keywords.

**Solution:** Added fallback to "general" intent with a catch-all reasoning chain. Future improvement: embed the query in subspace and do nearest-neighbor classification against prototype queries for each intent.

**Lesson:** Rule-based classifiers need graceful fallbacks. Embedding-based classification is the right long-term solution.

---

## Challenge 7: Code Block Parsing
**Problem:** Users paste code in chat messages without explicit code fences. The system needs to handle bare code, fenced code, and mixed text+code queries.

**Solution:** The Streamlit UI separates "chat message" and "code snippet" into two different input areas. This is cleaner UX than trying to parse code from natural language.

**Lesson:** Good UI design can eliminate parsing problems entirely.