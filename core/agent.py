import time
import re
from typing import TypedDict, List, Dict, Any, Optional
from langgraph.graph import StateGraph, END

from core.config import (
    MODE_AUTO, MODE_GENERAL, MODE_WEB, MODE_RAG,
    TOP_K_RETRIEVAL
)
from core.llm_provider import LLMProvider
from core.web_search import WebSearchTool
from core.rag_engine import EnterpriseRAGEngine
from core.memory import MemoryManager

# Define Agent State
class AgentState(TypedDict):
    session_id: str
    query: str
    user_selected_mode: str
    route: str
    confidence: float
    reasoning: str
    context: str
    response: str
    sources: List[Dict[str, Any]]
    latencies: Dict[str, float]
    error: Optional[str]

class MultiModeAgentOrchestrator:
    """
    LangGraph-powered Multi-Mode Agent Orchestrator.
    Handles dynamic intent classification, selective tool execution,
    contextual memory integration, and strict grounding verification.
    """

    def __init__(
        self,
        llm_provider: LLMProvider,
        rag_engine: EnterpriseRAGEngine,
        web_search_tool: WebSearchTool,
        memory_manager: MemoryManager
    ):
        self.llm = llm_provider
        self.rag = rag_engine
        self.search = web_search_tool
        self.memory = memory_manager
        self.workflow = self._build_graph()

    def _build_graph(self) -> StateGraph:
        graph = StateGraph(AgentState)

        # Add Nodes
        graph.add_node("classify_intent", self._node_classify_intent)
        graph.add_node("general_chat", self._node_general_chat)
        graph.add_node("web_search", self._node_web_search)
        graph.add_node("rag_retrieval", self._node_rag_retrieval)

        # Add Conditional Routing
        graph.set_entry_point("classify_intent")
        graph.add_conditional_edges(
            "classify_intent",
            self._route_decision,
            {
                "general": "general_chat",
                "web": "web_search",
                "rag": "rag_retrieval"
            }
        )

        # Set terminations
        graph.add_edge("general_chat", END)
        graph.add_edge("web_search", END)
        graph.add_edge("rag_retrieval", END)

        return graph.compile()

    # -------------------------------------------------------------
    # Intent Classification & Dynamic Routing
    # -------------------------------------------------------------
    def _node_classify_intent(self, state: AgentState) -> Dict[str, Any]:
        start = time.time()
        selected_mode = state.get("user_selected_mode", MODE_AUTO)
        query = state["query"].strip()
        lower_query = query.lower()

        # If user explicitly overrode the mode, honor it
        if selected_mode == MODE_GENERAL:
            return {
                "route": "general",
                "confidence": 1.0,
                "reasoning": "User explicitly selected General Chat Mode (LLM only; external tools disabled).",
                "latencies": {"router": round(time.time() - start, 4)}
            }
        elif selected_mode == MODE_WEB:
            return {
                "route": "web",
                "confidence": 1.0,
                "reasoning": "User explicitly selected Web Search Mode (Live DuckDuckGo queries enabled).",
                "latencies": {"router": round(time.time() - start, 4)}
            }
        elif selected_mode == MODE_RAG:
            return {
                "route": "rag",
                "confidence": 1.0,
                "reasoning": "User explicitly selected Enterprise RAG Mode (Internal document vector index).",
                "latencies": {"router": round(time.time() - start, 4)}
            }

        # Dynamic Agent Routing (Auto Mode)
        # 1. Check for Enterprise Document Keywords (RAG)
        enterprise_keywords = [
            "policy", "handbook", "leave", "pto", "vacation", "sick leave",
            "onboard", "hr", "proposal", "sprint", "contract", "salary",
            "security policy", "vpn", "mfa", "yubikey", "confidential", "tier 1",
            "tier 2", "tier 3", "internal document", "uploaded", "neostats",
            "project proposal", "christ university", "department"
        ]
        
        # 2. Check for Real-time / Temporal Keywords (Web Search)
        web_keywords = [
            "latest", "recent", "today", "yesterday", "current", "news",
            "stock", "market", "weather", "price", "trending", "released",
            "update", "2025", "2026", "events", "who won", "breaking"
        ]

        # Check document relevance in existing RAG index
        doc_match_count = sum(1 for kw in enterprise_keywords if kw in lower_query)
        web_match_count = sum(1 for kw in web_keywords if kw in lower_query)

        # Quick pre-retrieval probe to see if query hits indexed document content
        probe_res = self.rag.retrieve(query, top_k=1)
        probe_score = probe_res.get("top_score", 0.0)

        if doc_match_count > 0 or probe_score > 0.25:
            route = "rag"
            confidence = min(0.98, 0.70 + (probe_score * 0.5) + (doc_match_count * 0.1))
            reasoning = (
                f"Query matched enterprise knowledge patterns (Score: {probe_score:.2f}, "
                f"Keywords: {doc_match_count}). Routing to Enterprise RAG Vector Store."
            )
        elif web_match_count > 0:
            route = "web"
            confidence = min(0.95, 0.75 + (web_match_count * 0.1))
            reasoning = (
                f"Query contains temporal or real-time indicators ({web_match_count} keywords matched). "
                f"Routing to DuckDuckGo Web Search Tool."
            )
        else:
            route = "general"
            confidence = 0.90
            reasoning = (
                "Query represents general reasoning, programming, or conceptual knowledge. "
                "Routing directly to Parametric LLM without external tools."
            )

        elapsed = time.time() - start
        latencies = state.get("latencies", {})
        latencies["router"] = round(elapsed, 4)

        return {
            "route": route,
            "confidence": round(confidence, 2),
            "reasoning": reasoning,
            "latencies": latencies
        }

    def _route_decision(self, state: AgentState) -> str:
        return state["route"]

    # -------------------------------------------------------------
    # Node 1: General Chat
    # -------------------------------------------------------------
    def _node_general_chat(self, state: AgentState) -> Dict[str, Any]:
        start = time.time()
        session_id = state["session_id"]
        query = state["query"]
        history_context = self.memory.get_context_for_prompt(session_id, max_turns=4)

        system_prompt = (
            "You are an Intelligent Conversational AI Assistant running in 'General Chat Mode'.\n"
            "Answer the user query using only your built-in parametric knowledge. "
            "Do NOT claim to have checked external websites or private enterprise documents. "
            "Maintain conversational context from previous messages if applicable.\n"
            "Be accurate, concise, helpful, and format with clear markdown."
        )

        user_prompt = f"User Query: {query}"
        if history_context:
            user_prompt = f"Recent Conversation History:\n{history_context}\n\n{user_prompt}"

        response = self.llm.generate(system_prompt, user_prompt, stream=False)
        elapsed = time.time() - start

        latencies = state.get("latencies", {})
        latencies["generation"] = round(elapsed, 4)
        latencies["total"] = round(latencies.get("router", 0) + elapsed, 4)

        return {
            "response": response,
            "sources": [],
            "latencies": latencies
        }

    # -------------------------------------------------------------
    # Node 2: Web Search Mode
    # -------------------------------------------------------------
    def _node_web_search(self, state: AgentState) -> Dict[str, Any]:
        start_tool = time.time()
        query = state["query"]
        session_id = state["session_id"]
        history_context = self.memory.get_context_for_prompt(session_id, max_turns=3)

        # 1. Execute Web Search via DuckDuckGo
        search_res = self.search.search(query, search_type="text")
        tool_latency = time.time() - start_tool

        sources = search_res.get("results", [])
        web_context = search_res.get("formatted_context", "")

        # 2. Synthesize using LLM
        start_gen = time.time()
        system_prompt = (
            "You are an Intelligent Conversational AI Assistant running in 'Web Search Mode'.\n"
            "You have retrieved real-time search results from the internet via DuckDuckGo. "
            "Use the provided web snippets to formulate a comprehensive, factual, and up-to-date answer.\n"
            "Cite web sources where relevant using [Source X] format. If the snippets don't have enough details, clearly state what was found."
        )

        user_prompt = f"User Query: {query}\n\nWeb Search Results:\n{web_context}"
        if history_context:
            user_prompt = f"Recent Conversation History:\n{history_context}\n\n{user_prompt}"

        response = self.llm.generate(system_prompt, user_prompt, stream=False)
        gen_latency = time.time() - start_gen

        latencies = state.get("latencies", {})
        latencies["tool"] = round(tool_latency, 4)
        latencies["generation"] = round(gen_latency, 4)
        latencies["total"] = round(latencies.get("router", 0) + tool_latency + gen_latency, 4)

        return {
            "response": response,
            "sources": sources,
            "latencies": latencies,
            "error": search_res.get("error")
        }

    # -------------------------------------------------------------
    # Node 3: Enterprise RAG Mode
    # -------------------------------------------------------------
    def _node_rag_retrieval(self, state: AgentState) -> Dict[str, Any]:
        start_retrieval = time.time()
        query = state["query"]
        session_id = state["session_id"]
        history_context = self.memory.get_context_for_prompt(session_id, max_turns=3)

        # 1. Retrieve from vector index
        rag_res = self.rag.retrieve(query, top_k=TOP_K_RETRIEVAL)
        retrieval_latency = time.time() - start_retrieval

        chunks = rag_res.get("chunks", [])
        formatted_context = rag_res.get("formatted_context", "")
        is_grounded = rag_res.get("is_grounded", False)

        # 2. If strictly not grounded (no relevant documents found), do not hallucinate!
        if not chunks or not is_grounded:
            not_found_msg = (
                "⚠️ **Enterprise Knowledge Base Notice**:\n\n"
                "I searched the indexed enterprise documents, but could not find relevant information "
                "addressing your query. Under strict enterprise grounding guidelines, I refrain from fabricating answers.\n\n"
                "**Suggestions**:\n"
                "- Upload a related document (.txt, .pdf, or .docx) in the sidebar.\n"
                "- Switch to **Web Search Mode** if this is public internet information."
            )
            latencies = state.get("latencies", {})
            latencies["retrieval"] = round(retrieval_latency, 4)
            latencies["total"] = round(latencies.get("router", 0) + retrieval_latency, 4)

            return {
                "response": not_found_msg,
                "sources": chunks,
                "latencies": latencies
            }

        # 3. Formulate grounded response with LLM
        start_gen = time.time()
        system_prompt = (
            "You are an authoritative Enterprise AI Assistant running in 'RAG Mode'.\n"
            "CRITICAL INSTRUCTION: Your answers must be STRICTLY grounded ONLY in the retrieved document context below. "
            "Do NOT speculate, assume, or fabricate any facts outside of the provided chunks.\n"
            "Always cite the source document name and Chunk ID when stating facts. "
            "If the information is only partially covered, clearly declare the scope."
        )

        user_prompt = f"User Query: {query}\n\nRetrieved Document Context:\n{formatted_context}"
        if history_context:
            user_prompt = f"Recent Conversation History:\n{history_context}\n\n{user_prompt}"

        response = self.llm.generate(system_prompt, user_prompt, stream=False)
        gen_latency = time.time() - start_gen

        # Format sources for UI display
        sources = []
        for c in chunks:
            sources.append({
                "title": f"{c['doc_name']} (Chunk #{c['chunk_id']})",
                "url": f"Document: {c['doc_name']}",
                "snippet": c["content"][:240] + ("..." if len(c["content"]) > 240 else ""),
                "score": c["score"],
                "source": "Enterprise Vector DB"
            })

        latencies = state.get("latencies", {})
        latencies["retrieval"] = round(retrieval_latency, 4)
        latencies["generation"] = round(gen_latency, 4)
        latencies["total"] = round(latencies.get("router", 0) + retrieval_latency + gen_latency, 4)

        return {
            "response": response,
            "sources": sources,
            "latencies": latencies
        }

    # -------------------------------------------------------------
    # Main Execution Invocation
    # -------------------------------------------------------------
    def run(
        self,
        session_id: str,
        query: str,
        user_selected_mode: str = MODE_AUTO
    ) -> Dict[str, Any]:
        """
        Executes LangGraph stateful execution flow for the given user query.
        Returns complete state including response, sources, routing trace, and latencies.
        """
        initial_state: AgentState = {
            "session_id": session_id,
            "query": query,
            "user_selected_mode": user_selected_mode,
            "route": "general",
            "confidence": 0.0,
            "reasoning": "",
            "context": "",
            "response": "",
            "sources": [],
            "latencies": {},
            "error": None
        }

        # Invoke LangGraph compiled workflow
        final_state = self.workflow.invoke(initial_state)

        # Build agent execution trace
        agent_trace = {
            "selected_mode": user_selected_mode,
            "executed_route": final_state["route"],
            "confidence": final_state.get("confidence", 1.0),
            "reasoning": final_state.get("reasoning", ""),
            "latencies": final_state.get("latencies", {})
        }

        # Save to SQLite memory
        self.memory.save_message(
            session_id=session_id,
            role="user",
            content=query
        )
        self.memory.save_message(
            session_id=session_id,
            role="assistant",
            content=final_state["response"],
            mode=final_state["route"],
            sources=final_state["sources"],
            agent_trace=agent_trace
        )

        return {
            "response": final_state["response"],
            "sources": final_state["sources"],
            "agent_trace": agent_trace,
            "latencies": final_state.get("latencies", {}),
            "error": final_state.get("error")
        }
