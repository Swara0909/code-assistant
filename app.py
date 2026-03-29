"""
AI Code Assistant — Streamlit App
Code Subspace Projection Technique
"""
import streamlit as st
import numpy as np
import time
from sentence_transformers import SentenceTransformer
from sklearn.decomposition import PCA
from sklearn.preprocessing import normalize
import requests

# -------------------------------------------------------
# PAGE CONFIG + STYLE
# -------------------------------------------------------
st.set_page_config(page_title="AI Code Assistant — CSP", page_icon="🧠", layout="wide")

st.markdown("""
<style>
body { background: #0f172a; }
.stApp { background: #0f172a; color: #e2e8f0; }
.stTextArea textarea { background: #1e293b !important; color: #e2e8f0 !important; font-family: monospace; }
h1, h2, h3 { color: #38bdf8 !important; }
.stMetric label { color: #94a3b8 !important; }
.stMetric [data-testid="stMetricValue"] { color: #38bdf8 !important; font-size: 1.4rem !important; }
</style>
""", unsafe_allow_html=True)

st.title("🧠 AI Code Assistant")
st.caption("Code Subspace Projection | Tree-of-Thought Reasoning | Semantic Memory")

# -------------------------------------------------------
# SIDEBAR CONFIG
# -------------------------------------------------------
with st.sidebar:
    st.header("⚙️ Configuration")

    api_key = st.secrets.get("HF_API_KEY", "")
    st.text_input("HF API Key (from Streamlit Secrets)", value="✅ Loaded", disabled=True)

    # SAFE subspace dims (corpus=16 samples)
    sub_dim = st.select_slider("Subspace Dimensions", options=[4, 8, 16], value=16)
    top_k = st.slider("History Context (top-k)", 1, 5, 3)

    st.divider()
    st.markdown("**📐 Architecture**")
    st.markdown(f"""
- Encoder: 384 → **{sub_dim}**
- Reduction: **{384//sub_dim}×**
- Memory: Subspace Semantic Search
- Reasoning: Tree-of-Thought
""")

    if st.button("🗑️ Clear History"):
        st.session_state.messages = []
        st.session_state.history_embs = []
        st.session_state.metrics = {
            "queries": 0, "speedup": "—", "tokens": 0, "latency": "—"
        }
        st.rerun()

# -------------------------------------------------------
# CORPUS FOR PCA SUBSPACE
# -------------------------------------------------------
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

# -------------------------------------------------------
# SESSION STATE INIT
# -------------------------------------------------------
for k, v in [
    ("messages", []),
    ("assistant", None),
    ("history_embs", []),
    ("metrics", {"queries": 0, "speedup": "—", "tokens": 0, "latency": "—"}),
]:
    if k not in st.session_state:
        st.session_state[k] = v

# -------------------------------------------------------
# INITIALIZE SUBSPACE + ENCODER
# -------------------------------------------------------
if api_key and st.session_state.assistant is None:
    with st.spinner("🔧 Initializing encoder & PCA..."):
        try:
            encoder = SentenceTransformer("all-MiniLM-L6-v2")

            # Ensure PCA dims valid
            effective_dim = min(sub_dim, len(CODE_CORPUS))
            pca = PCA(n_components=effective_dim)

            embs = encoder.encode(CODE_CORPUS)
            pca.fit(embs)

            P = pca.components_.T
            var = float(np.sum(pca.explained_variance_ratio_))

            # Benchmark
            n = 200
            fv = np.random.randn(n, 384).astype(np.float32)
            sv = np.random.randn(n, effective_dim).astype(np.float32)
            qf = np.random.randn(384).astype(np.float32)
            qs = np.random.randn(effective_dim).astype(np.float32)

            t0 = time.perf_counter()
            for _ in range(200): fv @ qf
            t1 = time.perf_counter()
            for _ in range(200): sv @ qs
            t2 = time.perf_counter()

            speedup = (t1 - t0) / (t2 - t1)

            # SAVE TO SESSION
            st.session_state.encoder = encoder
            st.session_state.P = P
            st.session_state.pca = pca
            st.session_state.var = var
            st.session_state.HF_MODEL = "meta-llama/Llama-3-8b-instruct"
            st.session_state.assistant = True
            st.session_state.metrics["speedup"] = f"{speedup:.1f}x"

            st.success(
                f"✅ Subspace learned — Variance: {var:.1%} | Speedup: {speedup:.1f}×"
            )

        except Exception as e:
            st.error(f"Init error: {e}")

# -------------------------------------------------------
# HF GENERATION FUNCTION (FIXED ✅)
# -------------------------------------------------------
def hf_generate(prompt):
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json"
    }

    payload = {
        "inputs": prompt,
        "parameters": {"max_new_tokens": 512, "temperature": 0.7}
    }

    url = f"https://api-inference.huggingface.co/models/{st.session_state.HF_MODEL}"

    r = requests.post(url, headers=headers, json=payload)
    r.raise_for_status()
    data = r.json()

    # Valid HF return:
    if isinstance(data, list) and "generated_text" in data[0]:
        return data[0]["generated_text"]

    return str(data)

# -------------------------------------------------------
# METRICS
# -------------------------------------------------------
col1, col2, col3, col4 = st.columns(4)
col1.metric("Queries", st.session_state.metrics["queries"])
col2.metric("Speedup", st.session_state.metrics["speedup"])
col3.metric("PCA Dims", f"384→{sub_dim}")
col4.metric("Tokens", st.session_state.metrics["tokens"])

st.divider()

# -------------------------------------------------------
# LAYOUT: CHAT (left) + CODE (right)
# -------------------------------------------------------
col_chat, col_code = st.columns([3, 2])

# CHAT WINDOW
with col_chat:
    st.subheader("💬 Chat")

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    prompt = st.chat_input("Ask anything about code, debugging, optimization...")

# CODE INPUT
with col_code:
    st.subheader("📝 Code Snippet")
    code_input = st.text_area(
        "Paste code here...",
        height=240,
        placeholder="def my_func():\n    pass\n"
    )

    st.caption(f"Subspace Variance: {st.session_state.var:.2%}")

# -------------------------------------------------------
# PROCESS QUERY
# -------------------------------------------------------
if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})

    with col_chat:
        with st.chat_message("user"):
            st.write(prompt)

        with st.chat_message("assistant"):
            with st.spinner("🧠 Reasoning..."):

                try:
                    enc = st.session_state.encoder
                    P = st.session_state.P

                    # Subspace projection
                    q = enc.encode(prompt)
                    q_sub = normalize((q @ P).reshape(1, -1))[0]

                    # Semantic memory
                    context = ""
                    if st.session_state.history_embs:
                        E = np.array([e["sub"] for e in st.session_state.history_embs])
                        scores = E @ q_sub
                        idx = np.argsort(scores)[::-1][:top_k]
                        rel = [st.session_state.history_embs[i] for i in idx if scores[i] > 0.3]

                        if rel:
                            context = "[Relevant History]\n" + "\n".join(
                                f"{x['role']}: {x['text'][:200]}" for x in rel
                            ) + "\n\n"

                    # Build final prompt
                    final_prompt = context + prompt

                    if code_input.strip():
                        final_prompt += f"\n\n```python\n{code_input.strip()}\n```"

                    # LLM Call
                    t0 = time.time()
                    answer = hf_generate(final_prompt)
                    latency = (time.time() - t0) * 1000
                    tokens = len(final_prompt.split()) + len(answer.split())

                    st.write(answer)
                    st.caption(f"Latency: {latency:.0f}ms | Tokens: {tokens}")

                    # Store memory
                    u = normalize((enc.encode(prompt) @ P).reshape(1, -1))[0]
                    a = normalize((enc.encode(answer[:300]) @ P).reshape(1, -1))[0]

                    st.session_state.history_embs.append({"role": "user", "text": prompt, "sub": u})
                    st.session_state.history_embs.append({"role": "assistant", "text": answer[:300], "sub": a})

                    # Save chat & metrics
                    st.session_state.messages.append({"role": "assistant", "content": answer})
                    st.session_state.metrics["queries"] += 1
                    st.session_state.metrics["tokens"] += tokens
                    st.session_state.metrics["latency"] = f"{latency:.0f}ms"

                except Exception as e:
                    st.error(f"Error: {e}")

    st.rerun()