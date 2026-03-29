"""
AI Code Assistant — Streamlit App
Code Subspace Projection Technique
"""
import streamlit as st
import numpy as np
import time
import os
from sentence_transformers import SentenceTransformer
from sklearn.decomposition import PCA
from sklearn.preprocessing import normalize
import anthropic

st.set_page_config(page_title="AI Code Assistant — CSP", page_icon="🧠", layout="wide")

st.markdown("""
<style>
body { background: #0f172a; }
.stApp { background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%); color: #e2e8f0; }
.stTextArea textarea { background: #1e293b !important; color: #e2e8f0 !important; font-family: monospace; }
h1, h2, h3 { color: #38bdf8 !important; }
.stMetric label { color: #94a3b8 !important; }
.stMetric [data-testid="stMetricValue"] { color: #38bdf8 !important; font-size: 1.4rem !important; }
</style>
""", unsafe_allow_html=True)

st.title("🧠 AI Code Assistant")
st.caption("Code Subspace Projection | Tree-of-Thought Reasoning | Semantic Memory")

# ── Sidebar ──
with st.sidebar:
    st.header("⚙️ Configuration")
    api_key = st.text_input("Anthropic API Key", type="password", placeholder="sk-ant-...")
    sub_dim = st.select_slider("Subspace Dimensions", options=[64, 128, 256], value=128)
    top_k = st.slider("History Context (top-k)", 1, 5, 3)
    st.divider()
    st.markdown("**📐 Architecture**")
    st.markdown(f"""
- Encoder: 384-dim → **{sub_dim}-dim**
- Reduction: **{384//sub_dim}x**
- Memory: Subspace Semantic Search
- Reasoning: Tree-of-Thought (3 paths)
""")
    if st.button("🗑️ Clear History"):
        st.session_state.messages = []
        st.session_state.history_embs = []
        st.session_state.metrics = {"queries": 0, "speedup": "—", "tokens": 0, "latency": "—"}
        st.rerun()

CODE_CORPUS = [
    "def function(args): return value",
    "class MyClass: def __init__(self): pass",
    "for i in range(n): array.append(element)",
    "try: risky_call() except Exception as e: handle(e)",
    "import numpy as np; arr = np.zeros((n, m))",
    "async function fetchData() { const res = await fetch(url); }",
    "SELECT id, name FROM users WHERE active = 1 ORDER BY name",
    "binary search algorithm O(log n) complexity sorted array",
    "recursion base case stack overflow depth limit",
    "hash map dictionary key value lookup O(1)",
    "memory leak garbage collection reference counting",
    "API endpoint REST HTTP GET POST JSON response",
    "unit test mock patch assert coverage pytest",
    "docker container image layer build deploy",
    "data structure linked list tree graph heap",
    "algorithm complexity time space big-O notation",
]

# ── Init State ──
for k, v in [("messages", []), ("assistant", None), ("history_embs", []),
             ("metrics", {"queries": 0, "speedup": "—", "tokens": 0, "latency": "—"})]:
    if k not in st.session_state:
        st.session_state[k] = v

# ── Initialize Backend ──
if api_key and st.session_state.assistant is None:
    with st.spinner("🔧 Loading encoder & learning code subspace projection matrix..."):
        try:
            encoder = SentenceTransformer("all-MiniLM-L6-v2")
            pca = PCA(n_components=sub_dim)
            embs = encoder.encode(CODE_CORPUS)
            pca.fit(embs)
            P = pca.components_.T  # (384, sub_dim)
            var = float(np.sum(pca.explained_variance_ratio_))

            # Benchmark
            n = 500
            fv = np.random.randn(n, 384).astype(np.float32)
            sv = np.random.randn(n, sub_dim).astype(np.float32)
            qf = np.random.randn(384).astype(np.float32)
            qs = np.random.randn(sub_dim).astype(np.float32)
            t0 = time.perf_counter()
            for _ in range(100): fv @ qf
            t1 = time.perf_counter()
            for _ in range(100): sv @ qs
            t2 = time.perf_counter()
            speedup = (t1 - t0) / (t2 - t1)

            st.session_state.encoder = encoder
            st.session_state.P = P
            st.session_state.pca = pca
            st.session_state.var = var
            st.session_state.client = anthropic.Anthropic(api_key=api_key)
            st.session_state.assistant = True
            st.session_state.metrics["speedup"] = f"{speedup:.1f}x"
            st.success(f"✅ Subspace learned! Variance retained: {var:.1%} | Speedup: {speedup:.1f}x")
        except Exception as e:
            st.error(f"Init error: {e}")

# ── Metrics ──
c1, c2, c3, c4 = st.columns(4)
c1.metric("Queries", st.session_state.metrics["queries"])
c2.metric("Similarity Speedup", st.session_state.metrics["speedup"])
c3.metric("Subspace Dims", f"384→{sub_dim}")
c4.metric("Total Tokens", st.session_state.metrics["tokens"])

st.divider()
col_chat, col_code = st.columns([3, 2])

# ── Chat ──
with col_chat:
    st.subheader("💬 Chat")
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
    prompt = st.chat_input("Explain code, find bugs, optimize, ask anything...")

# ── Code Panel ──
with col_code:
    st.subheader("📝 Code Snippet")
    code_input = st.text_area("Paste code here", height=220,
                               placeholder="def my_func():\n    pass  # paste your code")
    with st.expander("🔍 Quick Example"):
        st.code("""def binary_search(arr, target):
    lo, hi = 0, len(arr)  # Bug: should be len(arr)-1
    while lo < hi:
        mid = (lo + hi) // 2
        if arr[mid] == target: return mid
        elif arr[mid] < target: lo = mid   # Bug: infinite loop
        else: hi = mid
    return -1""", language="python")
    if st.session_state.assistant:
        var_pct = getattr(st.session_state, 'var', 0)
        if hasattr(st.session_state, 'var'):
            st.info(f"📐 Subspace: {sub_dim}-dim | Variance: {st.session_state.var:.1%}")

# ── Process ──
if prompt:
    if not st.session_state.assistant:
        st.warning("⚠️ Enter your Anthropic API key in the sidebar first!")
    else:
        st.session_state.messages.append({"role": "user", "content": prompt})
        with col_chat:
            with st.chat_message("user"):
                st.markdown(prompt)
            with st.chat_message("assistant"):
                with st.spinner("🧠 Projecting → Reasoning → Generating..."):
                    try:
                        enc = st.session_state.encoder
                        P   = st.session_state.P
                        cli = st.session_state.client

                        q_full = enc.encode(prompt)
                        q_sub  = normalize((q_full @ P).reshape(1, -1))[0]

                        # Semantic history retrieval in subspace
                        context = ""
                        if st.session_state.history_embs:
                            E = np.array([e["sub"] for e in st.session_state.history_embs])
                            scores = E @ q_sub
                            top_idx = np.argsort(scores)[::-1][:top_k]
                            rel = [st.session_state.history_embs[i]
                                   for i in top_idx if scores[i] > 0.3]
                            if rel:
                                context = "[Semantic Context from History]\n"
                                context += "\n".join(
                                    f"{r['role']}: {r['text'][:200]}" for r in rel)
                                context += "\n\n"

                        # Tree-of-Thought intent classification
                        q_lower = prompt.lower()
                        if any(w in q_lower for w in ["explain","what","how","describe","what is"]):
                            intent = "explain"
                            chain = ["Identify language, paradigm & structure",
                                     "Trace data flow and control flow",
                                     "Summarize purpose and output clearly"]
                        elif any(w in q_lower for w in ["fix","bug","error","wrong","broken","issue"]):
                            intent = "fix"
                            chain = ["Identify syntax/runtime/logic errors",
                                     "Check edge cases: None, empty, overflow",
                                     "Propose minimal fix with explanation"]
                        elif any(w in q_lower for w in ["improve","optimize","better","faster","refactor"]):
                            intent = "improve"
                            chain = ["Analyze time & space complexity (Big-O)",
                                     "Check readability, naming, structure",
                                     "Suggest concrete improvements with code"]
                        else:
                            intent = "general"
                            chain = ["Understand the question deeply",
                                     "Identify relevant concepts/algorithms",
                                     "Answer with examples and code blocks"]

                        system = (
                            "You are an expert AI Code Assistant. "
                            "Be concise, technical, use code blocks with language tags.\n"
                            f"[Tree-of-Thought — {intent.upper()}]\n"
                            + "\n".join(f"  {i+1}. {s}" for i, s in enumerate(chain))
                        )
                        user_content = context + prompt
                        if code_input.strip():
                            lang = "python" if "def " in code_input or "import " in code_input else ""
                            user_content += f"\n\n```{lang}\n{code_input.strip()}\n```"

                        t0 = time.time()
                        resp = cli.messages.create(
                            model="claude-sonnet-4-20250514",
                            max_tokens=1024,
                            system=system,
                            messages=[{"role": "user", "content": user_content}],
                        )
                        latency = (time.time() - t0) * 1000
                        answer = resp.content[0].text
                        tokens = resp.usage.input_tokens + resp.usage.output_tokens

                        st.markdown(answer)
                        st.caption(
                            f"⚡ Intent: `{intent}` | "
                            f"Latency: `{latency:.0f}ms` | "
                            f"Tokens: `{tokens}` | "
                            f"Speedup: `{st.session_state.metrics['speedup']}`"
                        )

                        # Store in subspace memory
                        u_sub = normalize((enc.encode(prompt) @ P).reshape(1,-1))[0]
                        a_sub = normalize((enc.encode(answer[:300]) @ P).reshape(1,-1))[0]
                        st.session_state.history_embs += [
                            {"role": "user",      "text": prompt,       "sub": u_sub},
                            {"role": "assistant",  "text": answer[:300], "sub": a_sub},
                        ]
                        st.session_state.messages.append({"role": "assistant", "content": answer})
                        st.session_state.metrics["queries"] += 1
                        st.session_state.metrics["tokens"] += tokens
                        st.session_state.metrics["latency"] = f"{latency:.0f}ms"

                    except Exception as e:
                        st.error(f"Error: {e}")
        st.rerun()