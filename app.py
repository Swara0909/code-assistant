import streamlit as st
import numpy as np

import streamlit as st
import numpy as np
import time
import requests
from sentence_transformers import SentenceTransformer

# Local modules (same directory)
from subspace import CodeSubspaceProjector
from reasoning import TreeOfThoughtReasoner, SubspaceMemory

# -------------------------------------------------------
# PAGE CONFIG
# -------------------------------------------------------
st.set_page_config(
    page_title="AI Code Assistant — CSP",
    page_icon="🧠",
    layout="wide",
)

st.markdown("""
<style>
body { background: #0f172a; }
.stApp { background: #0f172a; color: #e2e8f0; }
.stTextArea textarea {
    background: #1e293b !important;
    color: #e2e8f0 !important;
    font-family: monospace;
}
h1, h2, h3 { color: #38bdf8 !important; }
.stMetric label { color: #94a3b8 !important; }
.stMetric [data-testid="stMetricValue"] {
    color: #38bdf8 !important;
    font-size: 1.4rem !important;
}
</style>
""", unsafe_allow_html=True)

st.title("🧠 AI Code Assistant")
st.caption("Code Subspace Projection | Tree-of-Thought Reasoning | Semantic Memory")

# -------------------------------------------------------
# SIDEBAR
# -------------------------------------------------------
with st.sidebar:
    st.header("⚙️ Configuration")

    # HF API key from Streamlit secrets
    hf_key = st.secrets.get("HF_API_KEY", "")
    if hf_key:
        st.success("✅ HF API Key loaded from secrets")
    else:
        st.warning("⚠️ Set HF_API_KEY in Streamlit secrets")

    # Subspace dim — kept intentionally HIGH to preserve signal
    # We show reduction is *possible*, not that we must destroy info
    sub_dim = st.select_slider(
        "Subspace Dimensions",
        options=[64, 96, 128],
        value=128,
        help="128 → 3× reduction vs 384-dim full space. Higher = more variance preserved."
    )

    top_k = st.slider("History Context (top-k)", 1, 5, 3)

    st.divider()
    st.markdown("**📐 Architecture**")
    st.markdown(f"""
- Encoder: `all-MiniLM-L6-v2` (384-dim)
- Subspace: **384 → {sub_dim}** via PCA
- Compute reduction: **{384 // sub_dim}×**
- Reasoning: Tree-of-Thought (4 paths)
- Memory: Subspace Semantic Search
- LLM: `Mistral-7B-Instruct-v0.3` (HF router free)
    """)

    st.divider()
    st.markdown("**🌳 ToT Reasoning Paths**")
    st.markdown("""
- `explain` → structure → flow → summary
- `fix` → locate error → edge cases → minimal fix
- `improve` → Big-O → readability → improvements
- `write` → requirements → design → clean code
    """)

    if st.button("🗑️ Clear History"):
        st.session_state.messages = []
        st.session_state.memory = SubspaceMemory()
        st.session_state.metrics = {
            "queries": 0, "speedup": "—", "tokens": 0, "latency": "—", "variance": "—"
        }
        st.rerun()

# -------------------------------------------------------
# SESSION STATE INIT
# -------------------------------------------------------
for k, v in [
    ("messages", []),
    ("projector", None),
    ("reasoner", None),
    ("memory", None),
    ("metrics", {"queries": 0, "speedup": "—", "tokens": 0, "latency": "—", "variance": "—"}),
]:
    if k not in st.session_state:
        st.session_state[k] = v

# -------------------------------------------------------
# INITIALIZE PROJECTOR + REASONER
# -------------------------------------------------------
if hf_key and st.session_state.projector is None:
    with st.spinner("🔧 Learning code subspace via PCA..."):
        try:
            encoder = SentenceTransformer("all-MiniLM-L6-v2")
            projector = CodeSubspaceProjector(encoder, sub_dim=sub_dim)
            projector.fit()  # uses built-in 64-sample corpus

            bench = projector.benchmark()
            var = projector.metrics.variance_explained
            speedup = bench["speedup"]

            st.session_state.projector = projector
            st.session_state.reasoner = TreeOfThoughtReasoner()
            st.session_state.memory = SubspaceMemory(max_entries=200)
            st.session_state.metrics["speedup"] = f"{speedup:.1f}×"
            st.session_state.metrics["variance"] = f"{var:.1%}"

            st.success(
                f"✅ Subspace ready — {bench['dim_reduction']} | "
                f"Variance: {var:.1%} | Speedup: {speedup:.1f}×"
            )
        except Exception as e:
            st.error(f"Init error: {e}")
            st.stop()

# -------------------------------------------------------
# HF GENERATION — FREE INFERENCE API
# -------------------------------------------------------
# Model: HuggingFaceH4/zephyr-7b-beta
#   - Free tier ✅, no Pro account needed
#   - Instruction-tuned, supports ChatML/system+user format
#   - Consistently available on HF Inference API
#
# Answer extraction fix:
#   HF returns generated_text = PROMPT + NEW_TOKENS
#   We must strip the prompt prefix to get only the answer.
# -------------------------------------------------------

HF_MODEL = "mistralai/Mistral-7B-Instruct-v0.3"


def hf_generate(system_prompt: str, user_message: str) -> str:
    """
    Call HuggingFace Router API (new endpoint, free tier).
    Uses /v1/chat/completions (OpenAI-compatible) format.
    Returns ONLY the assistant's reply.
    """
    headers = {
        "Authorization": f"Bearer {hf_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": HF_MODEL,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user",   "content": user_message},
        ],
        "max_tokens": 600,
        "temperature": 0.4,
    }

    url = "https://router.huggingface.co/v1/chat/completions"
    resp = requests.post(url, headers=headers, json=payload, timeout=60)
    resp.raise_for_status()
    data = resp.json()

    # OpenAI-compatible response shape
    try:
        answer = data["choices"][0]["message"]["content"].strip()
        return answer if answer else "⚠️ Model returned an empty response. Try rephrasing."
    except (KeyError, IndexError):
        pass

    if isinstance(data, dict) and "error" in data:
        err = data["error"]
        if "loading" in str(err).lower():
            return "⏳ Model is loading. Wait ~20 seconds and try again."
        return f"⚠️ HF API error: {err}"

    return f"⚠️ Unexpected response: {str(data)[:300]}"


# -------------------------------------------------------
# METRICS BAR
# -------------------------------------------------------
m = st.session_state.metrics
col1, col2, col3, col4, col5 = st.columns(5)
col1.metric("Queries", m["queries"])
col2.metric("Speedup", m["speedup"])
col3.metric("Dims", f"384→{sub_dim}")
col4.metric("Variance", m["variance"])
col5.metric("Last Latency", m["latency"])

st.divider()

# -------------------------------------------------------
# LAYOUT
# -------------------------------------------------------
col_chat, col_code = st.columns([3, 2])

with col_chat:
    st.subheader("💬 Chat")
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    prompt = st.chat_input("Ask about code: explain, debug, optimize, or write...")

with col_code:
    st.subheader("📝 Code Snippet (optional)")
    code_input = st.text_area(
        "Paste your code here...",
        height=280,
        placeholder="def my_func():\n    pass\n",
    )
    if st.session_state.projector:
        var = st.session_state.projector.metrics.variance_explained
        st.caption(
            f"📊 Subspace variance retained: **{var:.2%}** | "
            f"Memory entries: {len(st.session_state.memory)}"
        )

# -------------------------------------------------------
# PROCESS QUERY
# -------------------------------------------------------
if prompt and st.session_state.projector:
    st.session_state.messages.append({"role": "user", "content": prompt})

    with col_chat:
        with st.chat_message("user"):
            st.write(prompt)

        with st.chat_message("assistant"):
            with st.spinner("🧠 Projecting into code subspace + reasoning..."):
                try:
                    projector: CodeSubspaceProjector = st.session_state.projector
                    reasoner: TreeOfThoughtReasoner = st.session_state.reasoner
                    memory: SubspaceMemory = st.session_state.memory

                    # 1. Project query into code subspace
                    q_full = projector.encoder.encode(prompt, show_progress_bar=False)
                    q_sub = projector.project(q_full)  # normalized (sub_dim,)

                    # 2. Retrieve relevant memory via subspace similarity
                    relevant = memory.retrieve(q_sub, top_k=top_k, min_score=0.25)
                    memory_context = memory.format_context(relevant, max_chars=250)

                    # 3. Build Tree-of-Thought structured prompt
                    intent = reasoner.detect_intent(prompt)
                    system_prompt, user_message, tot_steps = reasoner.build_prompt(
                        query=prompt,
                        code_snippet=code_input,
                        memory_context=memory_context,
                    )

                    # Show which ToT path was chosen
                    with st.expander(f"🌳 ToT Path: `{intent}` | {len(relevant)} memory hits", expanded=False):
                        for s in tot_steps:
                            st.markdown(f"- {s}")
                        if memory_context:
                            st.markdown(f"**Memory context injected:**\n```\n{memory_context}\n```")

                    # 4. Call HF LLM
                    t0 = time.time()
                    answer = hf_generate(system_prompt, user_message)
                    latency_ms = (time.time() - t0) * 1000

                    # 5. Display answer
                    st.markdown(answer)

                    token_count = len(prompt.split()) + len(answer.split())
                    st.caption(
                        f"⚡ Latency: {latency_ms:.0f}ms | "
                        f"~{token_count} tokens | "
                        f"Intent: `{intent}` | "
                        f"Subspace: 384→{projector.sub_dim}"
                    )

                    # 6. Store in subspace memory
                    a_full = projector.encoder.encode(answer[:400], show_progress_bar=False)
                    a_sub = projector.project(a_full)

                    memory.add("user", prompt, q_sub)
                    memory.add("assistant", answer[:400], a_sub)

                    # 7. Save to chat history + update metrics
                    st.session_state.messages.append({"role": "assistant", "content": answer})
                    st.session_state.metrics["queries"] += 1
                    st.session_state.metrics["tokens"] += token_count
                    st.session_state.metrics["latency"] = f"{latency_ms:.0f}ms"

                except requests.exceptions.Timeout:
                    st.error("⏱️ HF API timed out. The model may be cold-starting. Wait ~20s and retry.")
                except requests.exceptions.HTTPError as e:
                    st.error(f"🔴 HF API HTTP error: {e}")
                except Exception as e:
                    st.error(f"❌ Error: {e}")
                    import traceback
                    st.code(traceback.format_exc())

elif prompt and not st.session_state.projector:
    st.warning("⚠️ System not initialized. Check your HF_API_KEY in Streamlit secrets.")

import time
import requests
from sentence_transformers import SentenceTransformer

# Local modules (same directory)
from subspace import CodeSubspaceProjector
from reasoning import TreeOfThoughtReasoner, SubspaceMemory

# -------------------------------------------------------
# PAGE CONFIG
# -------------------------------------------------------
st.set_page_config(
    page_title="AI Code Assistant — CSP",
    page_icon="🧠",
    layout="wide",
)

st.markdown("""
<style>
body { background: #0f172a; }
.stApp { background: #0f172a; color: #e2e8f0; }
.stTextArea textarea {
    background: #1e293b !important;
    color: #e2e8f0 !important;
    font-family: monospace;
}
h1, h2, h3 { color: #38bdf8 !important; }
.stMetric label { color: #94a3b8 !important; }
.stMetric [data-testid="stMetricValue"] {
    color: #38bdf8 !important;
    font-size: 1.4rem !important;
}
</style>
""", unsafe_allow_html=True)

st.title("🧠 AI Code Assistant")
st.caption("Code Subspace Projection | Tree-of-Thought Reasoning | Semantic Memory")

# -------------------------------------------------------
# SIDEBAR
# -------------------------------------------------------
with st.sidebar:
    st.header("⚙️ Configuration")

    # HF API key from Streamlit secrets
    hf_key = st.secrets.get("HF_API_KEY", "")
    if hf_key:
        st.success("✅ HF API Key loaded from secrets")
    else:
        st.warning("⚠️ Set HF_API_KEY in Streamlit secrets")

    # Subspace dim — kept intentionally HIGH to preserve signal
    # We show reduction is *possible*, not that we must destroy info
    sub_dim = st.select_slider(
        "Subspace Dimensions",
        options=[64, 96, 128],
        value=128,
        help="128 → 3× reduction vs 384-dim full space. Higher = more variance preserved."
    )

    top_k = st.slider("History Context (top-k)", 1, 5, 3)

    st.divider()
    st.markdown("**📐 Architecture**")
    st.markdown(f"""
- Encoder: `all-MiniLM-L6-v2` (384-dim)
- Subspace: **384 → {sub_dim}** via PCA
- Compute reduction: **{384 // sub_dim}×**
- Reasoning: Tree-of-Thought (4 paths)
- Memory: Subspace Semantic Search
- LLM: `zephyr-7b-beta` (HF free API)
    """)

    st.divider()
    st.markdown("**🌳 ToT Reasoning Paths**")
    st.markdown("""
- `explain` → structure → flow → summary
- `fix` → locate error → edge cases → minimal fix
- `improve` → Big-O → readability → improvements
- `write` → requirements → design → clean code
    """)

    if st.button("🗑️ Clear History"):
        st.session_state.messages = []
        st.session_state.memory = SubspaceMemory()
        st.session_state.metrics = {
            "queries": 0, "speedup": "—", "tokens": 0, "latency": "—", "variance": "—"
        }
        st.rerun()

# -------------------------------------------------------
# SESSION STATE INIT
# -------------------------------------------------------
for k, v in [
    ("messages", []),
    ("projector", None),
    ("reasoner", None),
    ("memory", None),
    ("metrics", {"queries": 0, "speedup": "—", "tokens": 0, "latency": "—", "variance": "—"}),
]:
    if k not in st.session_state:
        st.session_state[k] = v

# -------------------------------------------------------
# INITIALIZE PROJECTOR + REASONER
# -------------------------------------------------------
if hf_key and st.session_state.projector is None:
    with st.spinner("🔧 Learning code subspace via PCA..."):
        try:
            encoder = SentenceTransformer("all-MiniLM-L6-v2")
            projector = CodeSubspaceProjector(encoder, sub_dim=sub_dim)
            projector.fit()  # uses built-in 64-sample corpus

            bench = projector.benchmark()
            var = projector.metrics.variance_explained
            speedup = bench["speedup"]

            st.session_state.projector = projector
            st.session_state.reasoner = TreeOfThoughtReasoner()
            st.session_state.memory = SubspaceMemory(max_entries=200)
            st.session_state.metrics["speedup"] = f"{speedup:.1f}×"
            st.session_state.metrics["variance"] = f"{var:.1%}"

            st.success(
                f"✅ Subspace ready — {bench['dim_reduction']} | "
                f"Variance: {var:.1%} | Speedup: {speedup:.1f}×"
            )
        except Exception as e:
            st.error(f"Init error: {e}")
            st.stop()

# -------------------------------------------------------
# HF GENERATION — FREE INFERENCE API
# -------------------------------------------------------
# Model: HuggingFaceH4/zephyr-7b-beta
#   - Free tier ✅, no Pro account needed
#   - Instruction-tuned, supports ChatML/system+user format
#   - Consistently available on HF Inference API
#
# Answer extraction fix:
#   HF returns generated_text = PROMPT + NEW_TOKENS
#   We must strip the prompt prefix to get only the answer.
# -------------------------------------------------------

HF_MODEL = "HuggingFaceH4/zephyr-7b-beta"


def hf_generate(system_prompt: str, user_message: str) -> str:
    """
    Call HuggingFace Inference API with a Zephyr-format prompt.
    Returns ONLY the model's new response (prompt stripped).
    """
    # Zephyr uses ChatML format
    full_prompt = (
        f"<|system|>\n{system_prompt}</s>\n"
        f"<|user|>\n{user_message}</s>\n"
        f"<|assistant|>\n"
    )

    headers = {
        "Authorization": f"Bearer {hf_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "inputs": full_prompt,
        "parameters": {
            "max_new_tokens": 600,
            "temperature": 0.4,
            "do_sample": True,
            "return_full_text": False,  # ← KEY FIX: return only new tokens
        },
    }

    url = f"https://api-inference.huggingface.co/models/{HF_MODEL}"
    resp = requests.post(url, headers=headers, json=payload, timeout=60)
    resp.raise_for_status()
    data = resp.json()

    # HF returns a list: [{"generated_text": "..."}]
    # With return_full_text=False, generated_text is ONLY the answer
    if isinstance(data, list) and data and "generated_text" in data[0]:
        answer = data[0]["generated_text"].strip()
        # Extra safety: if somehow prompt is still echoed, strip it
        if answer.startswith(full_prompt):
            answer = answer[len(full_prompt):].strip()
        return answer if answer else "⚠️ Model returned an empty response. Try rephrasing."

    # Handle loading / error responses from HF
    if isinstance(data, dict):
        if "error" in data:
            err = data["error"]
            if "loading" in err.lower():
                return "⏳ Model is loading on HuggingFace servers. Wait ~20 seconds and try again."
            return f"⚠️ HF API error: {err}"

    return f"⚠️ Unexpected response format: {str(data)[:300]}"


# -------------------------------------------------------
# METRICS BAR
# -------------------------------------------------------
m = st.session_state.metrics
col1, col2, col3, col4, col5 = st.columns(5)
col1.metric("Queries", m["queries"])
col2.metric("Speedup", m["speedup"])
col3.metric("Dims", f"384→{sub_dim}")
col4.metric("Variance", m["variance"])
col5.metric("Last Latency", m["latency"])

st.divider()

# -------------------------------------------------------
# LAYOUT
# -------------------------------------------------------
col_chat, col_code = st.columns([3, 2])

with col_chat:
    st.subheader("💬 Chat")
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    prompt = st.chat_input("Ask about code: explain, debug, optimize, or write...")

with col_code:
    st.subheader("📝 Code Snippet (optional)")
    code_input = st.text_area(
        "Paste your code here...",
        height=280,
        placeholder="def my_func():\n    pass\n",
    )
    if st.session_state.projector:
        var = st.session_state.projector.metrics.variance_explained
        st.caption(
            f"📊 Subspace variance retained: **{var:.2%}** | "
            f"Memory entries: {len(st.session_state.memory)}"
        )

# -------------------------------------------------------
# PROCESS QUERY
# -------------------------------------------------------
if prompt and st.session_state.projector:
    st.session_state.messages.append({"role": "user", "content": prompt})

    with col_chat:
        with st.chat_message("user"):
            st.write(prompt)

        with st.chat_message("assistant"):
            with st.spinner("🧠 Projecting into code subspace + reasoning..."):
                try:
                    projector: CodeSubspaceProjector = st.session_state.projector
                    reasoner: TreeOfThoughtReasoner = st.session_state.reasoner
                    memory: SubspaceMemory = st.session_state.memory

                    # 1. Project query into code subspace
                    q_full = projector.encoder.encode(prompt, show_progress_bar=False)
                    q_sub = projector.project(q_full)  # normalized (sub_dim,)

                    # 2. Retrieve relevant memory via subspace similarity
                    relevant = memory.retrieve(q_sub, top_k=top_k, min_score=0.25)
                    memory_context = memory.format_context(relevant, max_chars=250)

                    # 3. Build Tree-of-Thought structured prompt
                    intent = reasoner.detect_intent(prompt)
                    system_prompt, user_message, tot_steps = reasoner.build_prompt(
                        query=prompt,
                        code_snippet=code_input,
                        memory_context=memory_context,
                    )

                    # Show which ToT path was chosen
                    with st.expander(f"🌳 ToT Path: `{intent}` | {len(relevant)} memory hits", expanded=False):
                        for s in tot_steps:
                            st.markdown(f"- {s}")
                        if memory_context:
                            st.markdown(f"**Memory context injected:**\n```\n{memory_context}\n```")

                    # 4. Call HF LLM
                    t0 = time.time()
                    answer = hf_generate(system_prompt, user_message)
                    latency_ms = (time.time() - t0) * 1000

                    # 5. Display answer
                    st.markdown(answer)

                    token_count = len(prompt.split()) + len(answer.split())
                    st.caption(
                        f"⚡ Latency: {latency_ms:.0f}ms | "
                        f"~{token_count} tokens | "
                        f"Intent: `{intent}` | "
                        f"Subspace: 384→{projector.sub_dim}"
                    )

                    # 6. Store in subspace memory
                    a_full = projector.encoder.encode(answer[:400], show_progress_bar=False)
                    a_sub = projector.project(a_full)

                    memory.add("user", prompt, q_sub)
                    memory.add("assistant", answer[:400], a_sub)

                    # 7. Save to chat history + update metrics
                    st.session_state.messages.append({"role": "assistant", "content": answer})
                    st.session_state.metrics["queries"] += 1
                    st.session_state.metrics["tokens"] += token_count
                    st.session_state.metrics["latency"] = f"{latency_ms:.0f}ms"

                except requests.exceptions.Timeout:
                    st.error("⏱️ HF API timed out. The model may be cold-starting. Wait ~20s and retry.")
                except requests.exceptions.HTTPError as e:
                    st.error(f"🔴 HF API HTTP error: {e}")
                except Exception as e:
                    st.error(f"❌ Error: {e}")
                    import traceback
                    st.code(traceback.format_exc())

elif prompt and not st.session_state.projector:
    st.warning("⚠️ System not initialized. Check your HF_API_KEY in Streamlit secrets.")
