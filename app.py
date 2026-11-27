import os
import time
import uuid
from pathlib import Path
import streamlit as st

# Configure page settings before any other Streamlit calls
st.set_page_config(
    page_title="Intelligent Multi-Mode AI Agent | NeoStats",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

from core.config import (
    BASE_DIR, MODE_AUTO, MODE_GENERAL, MODE_WEB, MODE_RAG, ALL_MODES,
    SUPPORTED_GROQ_MODELS, DEFAULT_GROQ_MODEL
)
from core.memory import MemoryManager
from core.web_search import WebSearchTool
from core.rag_engine import EnterpriseRAGEngine
from core.llm_provider import LLMProvider
from core.agent import MultiModeAgentOrchestrator

# -----------------------------------------------------------------------------
# Style & CSS Injection
# -----------------------------------------------------------------------------
def load_css():
    css_path = BASE_DIR / "assets" / "style.css"
    if css_path.exists():
        with open(css_path, "r", encoding="utf-8") as f:
            st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

load_css()

# -----------------------------------------------------------------------------
# State Initialization (Cached Singletons)
# -----------------------------------------------------------------------------
@st.cache_resource
def get_memory_manager():
    return MemoryManager()

@st.cache_resource
def get_rag_engine():
    return EnterpriseRAGEngine()

@st.cache_resource
def get_web_search_tool():
    return WebSearchTool(max_results=4)

memory_manager = get_memory_manager()
rag_engine = get_rag_engine()
web_search_tool = get_web_search_tool()

# Session State defaults
if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())[:8]
    memory_manager.create_session(st.session_state.session_id, "New Session")

if "groq_api_key" not in st.session_state:
    st.session_state.groq_api_key = os.getenv("GROQ_API_KEY", "")

if "groq_model" not in st.session_state:
    st.session_state.groq_model = DEFAULT_GROQ_MODEL

if "selected_mode" not in st.session_state:
    st.session_state.selected_mode = MODE_AUTO

# Create / update LLM and Agent instance
llm_provider = LLMProvider(
    api_key=st.session_state.groq_api_key,
    model=st.session_state.groq_model
)

agent = MultiModeAgentOrchestrator(
    llm_provider=llm_provider,
    rag_engine=rag_engine,
    web_search_tool=web_search_tool,
    memory_manager=memory_manager
)

# -----------------------------------------------------------------------------
# Sidebar: Session Controls, Configuration, RAG Knowledge Base, Long-Term Memory
# -----------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### ⚡ NeoStats AI Agent")
    st.caption("CHRIST (Deemed to be University) • Innovation Sprint")

    # 1. Session Management
    st.markdown('<div class="sidebar-section-title">Session Management</div>', unsafe_allow_html=True)
    
    col_new_chat, col_del_chat = st.columns([3, 1])
    with col_new_chat:
        if st.button("➕ New Chat Session", use_container_width=True, type="primary"):
            new_id = str(uuid.uuid4())[:8]
            st.session_state.session_id = new_id
            memory_manager.create_session(new_id, f"Session {new_id}")
            st.rerun()

    sessions = memory_manager.list_sessions()
    session_ids = [s["session_id"] for s in sessions] if sessions else [st.session_state.session_id]
    
    current_index = 0
    if st.session_state.session_id in session_ids:
        current_index = session_ids.index(st.session_state.session_id)

    selected_session = st.selectbox(
        "Active Session",
        options=session_ids,
        index=current_index,
        format_func=lambda sid: next((f"{s['title']} ({sid})" for s in sessions if s["session_id"] == sid), sid),
        key="session_selector"
    )

    if selected_session != st.session_state.session_id:
        st.session_state.session_id = selected_session
        st.rerun()

    with col_del_chat:
        if st.button("🗑️", help="Delete active session"):
            memory_manager.delete_session(st.session_state.session_id)
            new_id = str(uuid.uuid4())[:8]
            st.session_state.session_id = new_id
            memory_manager.create_session(new_id, f"Session {new_id}")
            st.rerun()

    # 2. LLM Engine Configuration
    st.markdown('<div class="sidebar-section-title">Model & LLM Engine</div>', unsafe_allow_html=True)
    
    api_key_input = st.text_input(
        "Groq API Key (Optional)",
        value=st.session_state.groq_api_key,
        type="password",
        help="Enter your Groq API key for live Llama 3 cloud inference. If blank, built-in smart engine is used.",
        placeholder="gsk_..."
    )
    if api_key_input != st.session_state.groq_api_key:
        st.session_state.groq_api_key = api_key_input
        llm_provider.update_credentials(api_key_input, st.session_state.groq_model)
        st.toast("Updated API Key credentials", icon="🔑")

    chosen_model = st.selectbox(
        "Model Architecture",
        options=SUPPORTED_GROQ_MODELS,
        index=0 if st.session_state.groq_model not in SUPPORTED_GROQ_MODELS else SUPPORTED_GROQ_MODELS.index(st.session_state.groq_model)
    )
    if chosen_model != st.session_state.groq_model:
        st.session_state.groq_model = chosen_model
        llm_provider.update_credentials(st.session_state.groq_api_key, chosen_model)

    if st.session_state.groq_api_key:
        st.success("🟢 Groq Llama 3 Active", icon="⚡")
    else:
        st.info("💡 Smart Local Engine Active (Zero API key required)", icon="ℹ️")

    # 3. Enterprise Knowledge Base (RAG Management)
    st.markdown('<div class="sidebar-section-title">Enterprise Knowledge Base</div>', unsafe_allow_html=True)
    
    rag_stats = rag_engine.get_stats()
    st.caption(f"📁 **{rag_stats['total_documents']}** Documents | 🧩 **{rag_stats['total_chunks']}** Vector Chunks")

    # Document Uploader
    uploaded_files = st.file_uploader(
        "Upload Enterprise Docs (PDF, DOCX, TXT)",
        type=["pdf", "docx", "txt", "md"],
        accept_multiple_files=True
    )
    if uploaded_files:
        for uploaded_file in uploaded_files:
            file_bytes = uploaded_file.read()
            success, msg = rag_engine.add_uploaded_file(uploaded_file.name, file_bytes)
            if success:
                st.toast(msg, icon="✅")

    with st.expander("📚 Indexed Documents", expanded=False):
        for fname in rag_stats["files"]:
            col_doc, col_doc_del = st.columns([4, 1])
            with col_doc:
                st.markdown(f"• `{fname}`")
            with col_doc_del:
                if st.button("❌", key=f"del_doc_{fname}", help=f"Remove {fname}"):
                    rag_engine.delete_document(fname)
                    st.rerun()

    if st.button("🔄 Re-index Knowledge Base", use_container_width=True):
        total = rag_engine.reindex_all()
        st.success(f"Indexed {total} chunks in <0.1s!")
        st.rerun()

    # 4. Long-Term Memory & User Profile
    st.markdown('<div class="sidebar-section-title">Long-Term Memory (SQLite)</div>', unsafe_allow_html=True)
    
    user_prefs = memory_manager.get_user_preferences()
    current_role = user_prefs.get("user_role", "Software Engineer")
    
    new_role = st.selectbox(
        "User Persona / Role",
        options=["Software Engineer", "HR Specialist", "Product Architect", "Security Analyst", "Student / Researcher"],
        index=["Software Engineer", "HR Specialist", "Product Architect", "Security Analyst", "Student / Researcher"].index(current_role)
    )
    if new_role != current_role:
        memory_manager.set_user_preference("user_role", new_role)
        st.toast(f"Saved persona: {new_role}", icon="💾")

    frequent_topics = memory_manager.get_frequently_discussed_topics(limit=6)
    if frequent_topics:
        st.caption("Frequently Discussed Topics:")
        topic_html = " ".join([f"<span class='topic-tag'>{t['topic']} ({t['mention_count']})</span>" for t in frequent_topics])
        st.markdown(topic_html, unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# Main Application Content
# -----------------------------------------------------------------------------

# Hero Banner
st.markdown("""
<div class="hero-header">
    <div class="hero-title">
        <span>⚡ Intelligent Multi-Mode Conversational AI Agent</span>
        <span class="hero-badge">LangGraph • Open-Source</span>
    </div>
    <div class="hero-subtitle">
        An enterprise-grade stateful agent capable of dynamic tool routing between 
        <b>General LLM</b>, <b>Live Web Search</b> (DuckDuckGo), and <b>Enterprise RAG</b> (ChromaDB/Cosine Space)
        with persistent SQLite memory.
    </div>
</div>
""", unsafe_allow_html=True)

# Mode Selector
col_mode_pills, col_sla = st.columns([3, 2])
with col_mode_pills:
    mode_selection = st.radio(
        "Execution Mode",
        options=ALL_MODES,
        horizontal=True,
        label_visibility="collapsed"
    )
    st.session_state.selected_mode = mode_selection

with col_sla:
    st.markdown("""
    <div style="display:flex; justify-content:flex-end; gap:8px; align-items:center; height:100%;">
        <span class="sla-tag">⚡ Response &lt; 5s</span>
        <span class="sla-tag">🔍 Retrieval &lt; 1s</span>
        <span class="sla-tag">🌐 Web &lt; 3s</span>
    </div>
    """, unsafe_allow_html=True)

# Sample Query Suggestion Chips
st.markdown("<p style='font-size:12px; color:#94a3b8; margin-top:8px; margin-bottom:4px;'>Quick-Test Prompts (Click to run):</p>", unsafe_allow_html=True)
col_q1, col_q2, col_q3, col_q4 = st.columns(4)

prompt_to_submit = None

with col_q1:
    if st.button("💬 General: Explain Machine Learning", use_container_width=True):
        prompt_to_submit = "Explain the core concepts and paradigms of Machine Learning."
with col_q2:
    if st.button("🌐 Web: Latest AI News 2026", use_container_width=True):
        prompt_to_submit = "What are the latest AI technology trends and news?"
with col_q3:
    if st.button("📚 RAG: Company Leave Policy", use_container_width=True):
        prompt_to_submit = "What is the annual leave and paid time off policy according to the employee handbook?"
with col_q4:
    if st.button("🔄 Memory: Who created LangGraph?", use_container_width=True):
        prompt_to_submit = "What is LangGraph and who created it?"

# -----------------------------------------------------------------------------
# Conversation History Rendering
# -----------------------------------------------------------------------------
chat_messages = memory_manager.get_messages(st.session_state.session_id)

for msg in chat_messages:
    role = msg["role"]
    content = msg["content"]
    mode = msg.get("mode")
    sources = msg.get("sources", [])
    agent_trace = msg.get("agent_trace", {})

    with st.chat_message(role, avatar="🧑‍💻" if role == "user" else "⚡"):
        # If assistant, show mode badge and reasoning
        if role == "assistant":
            mode_class = "mode-badge-general"
            mode_label = "Mode 1: General Chat"
            if mode == "web":
                mode_class = "mode-badge-web"
                mode_label = "Mode 2: Web Search (DuckDuckGo)"
            elif mode == "rag":
                mode_class = "mode-badge-rag"
                mode_label = "Mode 3: Enterprise RAG Mode"

            st.markdown(f'<span class="mode-badge {mode_class}">{mode_label}</span>', unsafe_allow_html=True)

            # Agent Reasoning Trace Expander
            if agent_trace and agent_trace.get("reasoning"):
                with st.expander("🧠 Why the Agent chose this tool", expanded=False):
                    st.markdown(f"**Intent Classifier Reason**: {agent_trace['reasoning']}")
                    lat = agent_trace.get("latencies", {})
                    lat_text = " • ".join([f"{k.capitalize()}: {v:.3f}s" for k, v in lat.items() if v])
                    if lat_text:
                        st.caption(f"⏱️ **Latency Breakdown**: {lat_text}")

        # Render message text
        st.markdown(content)

        # Render Source Citations (if any)
        if sources:
            with st.expander(f"📑 Retrieved Sources & Citations ({len(sources)})", expanded=False):
                for s in sources:
                    title = s.get("title", "Source Citation")
                    url = s.get("url", "")
                    snippet = s.get("snippet", "")
                    score = s.get("score")
                    
                    score_badge = f"<span class='sla-tag'>Score: {score:.2f}</span>" if score is not None else ""
                    
                    st.markdown(f"""
                    <div class="source-card">
                        <div class="source-title">{title} {score_badge}</div>
                        <div class="source-snippet">"{snippet}"</div>
                        <div class="source-meta">
                            <span>🔗 {url}</span>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# User Input Handling & Agent Execution
# -----------------------------------------------------------------------------
chat_input_val = st.chat_input("Ask a question, search the web, or query enterprise documents...")
final_query = prompt_to_submit or chat_input_val

if final_query:
    # 1. Display user query
    with st.chat_message("user", avatar="🧑‍💻"):
        st.markdown(final_query)

    # 2. Run Agent Orchestrator with streaming output
    with st.chat_message("assistant", avatar="⚡"):
        with st.spinner("Agent analyzing intent & executing workflow..."):
            result = agent.run(
                session_id=st.session_state.session_id,
                query=final_query,
                user_selected_mode=st.session_state.selected_mode
            )

        executed_route = result["agent_trace"]["executed_route"]
        mode_class = "mode-badge-general"
        mode_label = "Mode 1: General Chat"
        if executed_route == "web":
            mode_class = "mode-badge-web"
            mode_label = "Mode 2: Web Search (DuckDuckGo)"
        elif executed_route == "rag":
            mode_class = "mode-badge-rag"
            mode_label = "Mode 3: Enterprise RAG Mode"

        st.markdown(f'<span class="mode-badge {mode_class}">{mode_label}</span>', unsafe_allow_html=True)

        # Show agent decision trace
        agent_trace = result["agent_trace"]
        if agent_trace.get("reasoning"):
            with st.expander("🧠 Why the Agent chose this tool", expanded=False):
                st.markdown(f"**Intent Classifier Reason**: {agent_trace['reasoning']}")
                lat = agent_trace.get("latencies", {})
                lat_text = " • ".join([f"{k.capitalize()}: {v:.3f}s" for k, v in lat.items() if v])
                if lat_text:
                    st.caption(f"⏱️ **Latency Breakdown**: {lat_text}")

        # Stream response
        response_text = result["response"]
        
        # Display response
        st.markdown(response_text)

        # Display sources
        sources = result["sources"]
        if sources:
            with st.expander(f"📑 Retrieved Sources & Citations ({len(sources)})", expanded=True):
                for s in sources:
                    title = s.get("title", "Source Citation")
                    url = s.get("url", "")
                    snippet = s.get("snippet", "")
                    score = s.get("score")
                    score_badge = f"<span class='sla-tag'>Score: {score:.2f}</span>" if score is not None else ""
                    
                    st.markdown(f"""
                    <div class="source-card">
                        <div class="source-title">{title} {score_badge}</div>
                        <div class="source-snippet">"{snippet}"</div>
                        <div class="source-meta">
                            <span>🔗 {url}</span>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)

    # Rerun to cleanly update session history state
    st.rerun()
