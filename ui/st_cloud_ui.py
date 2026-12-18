import os
import re
import streamlit as st
import requests
import time
import uuid
import logfire


# Initialize Logfire
try:
    _token = st.secrets.get("LOGFIRE_TOKEN", os.getenv("LOGFIRE_TOKEN"))
    _has_credentials = bool(_token) or os.path.exists(
        os.path.join(".logfire", "logfire_credentials.json")
    )
    logfire.configure(token=_token, service_name="rag-ui", send_to_logfire="if-token-present")
    logfire.instrument_requests()  # propagates trace context to the FastAPI backend
    LOGFIRE_STATUS = "Connected & Tracing" if _has_credentials else "Local only (no credentials)"
except Exception:
    LOGFIRE_STATUS = "Standby (Logfire unavailable)"

# --- PAGE CONFIG ---
st.set_page_config(
    page_title="Enterprise Agentic RAG",
    page_icon="🤖",
    layout="wide",
)

# Guardrails, retrieval and generation can exceed a minute under provider rate limits.
REQUEST_TIMEOUT_SECONDS = 120

# Typewriter effect: reveal the answer in at most this many updates, so long answers
# don't spend seconds re-rendering markdown once per character.
STREAM_UPDATES = 60
STREAM_DELAY_SECONDS = 0.02


def stream_answer(placeholder, text: str) -> None:
    words = re.split(r"(?<=\s)", text)
    step = max(1, len(words) // STREAM_UPDATES)
    for end in range(step, len(words), step):
        placeholder.markdown("".join(words[:end]) + "▌")
        time.sleep(STREAM_DELAY_SECONDS)
    placeholder.markdown(text)


# --- AVATARS ---
AI_AVATAR = "🤖"
USER_AVATAR = "👤"

# --- SESSION MANAGEMENT ---
if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())
    logfire.info(f"✨ New User Session Created: {st.session_state.session_id}")

if "messages" not in st.session_state:
    st.session_state.messages = []

# --- SIDEBAR ---
with st.sidebar:
    st.title("🧠 Agent OS")
    st.markdown("---")

    base_url = st.secrets.get("BACKEND_URL", os.getenv("BACKEND_URL", "http://localhost:8000"))

    st.markdown("---")
    st.success(f"Logfire: {LOGFIRE_STATUS}")
    st.info(f"Memory ID: {st.session_state.session_id[:8]}")

    if st.button("🗑️ Clear History & Memory", width="stretch", type="primary"):
        logfire.warning(f"🗑️ Memory Wipe Triggered for session: {st.session_state.session_id}")
        st.session_state.messages = []
        st.session_state.session_id = str(uuid.uuid4())
        st.rerun()

# --- MAIN CHAT ---
st.title("🤖 Enterprise Agentic Assistant")

# Display history
for message in st.session_state.messages:
    avatar = AI_AVATAR if message["role"] == "assistant" else USER_AVATAR
    with st.chat_message(message["role"], avatar=avatar):
        st.markdown(message["content"])

# Chat Input
if prompt := st.chat_input("Ask about your documentation..."):
    # START TRACE: User Interaction
    with logfire.span("💬 User Chat Interaction", session_id=st.session_state.session_id):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user", avatar=USER_AVATAR):
            st.markdown(prompt)

        # Assistant Response
        with st.chat_message("assistant", avatar=AI_AVATAR):
            data = {}
            with st.status("🔍 Agent is thinking...", expanded=True) as status:
                try:
                    with logfire.span("📡 Calling RAG Backend"):
                        url = f"{base_url}/query"
                        payload = {"q": prompt, "thread_id": st.session_state.session_id}
                        response = requests.post(url, json=payload, timeout=REQUEST_TIMEOUT_SECONDS)

                        if response.status_code != 200:
                            st.error(f"Backend returned HTTP {response.status_code}.")
                            st.stop()

                        data = response.json()

                    steps = data.get("thought_process", [])
                    for step in steps:
                        st.markdown(f"⚙️ {step}", unsafe_allow_html=False)

                    status.update(label="✅ Answer Synthesized", state="complete", expanded=False)

                except Exception as e:
                    logfire.error(f"❌ UI-Backend Connection Failed: {e}")
                    status.update(label="❌ Connection Failed", state="error")
                    st.error("Backend Offline.")
                    st.stop()

            # Answer streaming — outside status so it's always visible
            answer_placeholder = st.empty()
            full_answer = data.get("answer", "No response.")

            stream_answer(answer_placeholder, full_answer)

            # Sources — outside status so they're visible after it collapses
            sources = data.get("sources", [])
            source_documents = data.get("source_documents", [])
            if source_documents:
                st.caption("📚 Sources: " + ", ".join(source_documents))
            if sources:
                with st.expander(f"📄 Retrieved Context ({len(sources)} chunks)"):
                    for i, source in enumerate(sources):
                        st.caption(f"Chunk {i + 1}")
                        st.info(source)
            else:
                st.caption("ℹ️ No context retrieved — conversational response.")

            st.session_state.messages.append({"role": "assistant", "content": full_answer})
            logfire.info("✅ Chat cycle completed successfully.")
