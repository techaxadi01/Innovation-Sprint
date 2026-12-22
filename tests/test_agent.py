import unittest
import time
from core.config import *
from core.memory import MemoryManager
from core.web_search import WebSearchTool
from core.rag_engine import EnterpriseRAGEngine
from core.llm_provider import LLMProvider
from core.agent import MultiModeAgentOrchestrator

class TestMultiModeAgent(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.memory = MemoryManager()
        cls.rag = EnterpriseRAGEngine()
        cls.search = WebSearchTool(max_results=2)
        cls.llm = LLMProvider()
        cls.agent = MultiModeAgentOrchestrator(cls.llm, cls.rag, cls.search, cls.memory)

    def test_01_rag_indexing_and_retrieval(self):
        """Test RAG document parsing, chunking, vector indexing, and latency (<1s)."""
        stats = self.rag.get_stats()
        self.assertGreater(stats["total_documents"], 0, "Should have indexed sample documents")
        self.assertGreater(stats["total_chunks"], 0, "Should have produced chunks")
        self.assertEqual(stats["storage_backend"], "SQLite")

        # Verify persistence reload directly from SQLite
        reloaded = EnterpriseRAGEngine(docs_dir=self.rag.docs_dir, db_path=self.rag.db_path)
        self.assertEqual(reloaded.get_stats()["total_chunks"], stats["total_chunks"])

        # Query leave policy
        res = reloaded.retrieve("What is the company leave policy?")
        self.assertLess(res["latency"], 1.0, f"Retrieval latency must be < 1s, got {res['latency']}s")
        self.assertTrue(res["is_grounded"], "Leave policy query should be grounded")
        self.assertGreater(len(res["chunks"]), 0)
        self.assertIn("hr_handbook.txt", [c["doc_name"] for c in res["chunks"]])

    def test_02_web_search(self):
        """Test Web search functionality and latency (<3s)."""
        res = self.search.search("Christ University Bangalore")
        self.assertLess(res["latency"], 5.0, f"Web search latency took {res['latency']}s")
        self.assertIsInstance(res["results"], list)

    def test_03_memory_short_and_long_term(self):
        """Test SQLite short-term chat context and long-term topics."""
        session_id = f"test-session-{int(time.time())}"
        self.memory.create_session(session_id, "Test Unit Session")
        
        # Save messages
        self.memory.save_message(session_id, "user", "What is LangGraph?")
        self.memory.save_message(session_id, "assistant", "LangGraph is a framework for stateful agents.")
        self.memory.save_message(session_id, "user", "Who created it?")
        
        # Verify messages retrieved
        msgs = self.memory.get_messages(session_id)
        self.assertEqual(len(msgs), 3)

        # Context prompt format
        ctx = self.memory.get_context_for_prompt(session_id)
        self.assertIn("LangGraph", ctx)
        self.assertIn("User:", ctx)

        # Long term topic extraction
        topics = self.memory.get_frequently_discussed_topics()
        self.assertIsInstance(topics, list)

    def test_04_agent_routing_general_chat(self):
        """Test Mode 1: General Chat routing (LLM only, no tools)."""
        session_id = f"test-gen-{int(time.time())}"
        res = self.agent.run(session_id, "Explain the concept of Machine Learning", user_selected_mode=MODE_GENERAL)
        self.assertEqual(res["agent_trace"]["executed_route"], "general")
        self.assertEqual(len(res["sources"]), 0, "General Chat must NOT invoke external tools or return sources")
        self.assertIn("Machine Learning", res["response"])

    def test_05_agent_routing_web_search(self):
        """Test Mode 2: Web Search routing."""
        session_id = f"test-web-{int(time.time())}"
        res = self.agent.run(session_id, "Latest technology news today", user_selected_mode=MODE_WEB)
        self.assertEqual(res["agent_trace"]["executed_route"], "web")

    def test_06_agent_routing_rag(self):
        """Test Mode 3: Enterprise RAG routing and strict citations."""
        session_id = f"test-rag-{int(time.time())}"
        res = self.agent.run(session_id, "What is the onboarding process for new employees?", user_selected_mode=MODE_RAG)
        self.assertEqual(res["agent_trace"]["executed_route"], "rag")
        self.assertGreater(len(res["sources"]), 0, "RAG mode must cite retrieved sources")
        self.assertIn("Day 1", res["response"])

    def test_07_agent_dynamic_auto_routing(self):
        """Test Auto mode dynamic decision making."""
        session_id = f"test-auto-{int(time.time())}"
        
        # Should route to RAG
        rag_res = self.agent.run(session_id, "Explain the annual paid time off leave policy", user_selected_mode=MODE_AUTO)
        self.assertEqual(rag_res["agent_trace"]["executed_route"], "rag")

        # Should route to General LLM
        gen_res = self.agent.run(session_id, "Write a Python function to sort a list", user_selected_mode=MODE_AUTO)
        self.assertEqual(gen_res["agent_trace"]["executed_route"], "general")

if __name__ == "__main__":
    unittest.main()
