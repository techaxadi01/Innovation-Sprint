import sqlite3
import json
import re
from datetime import datetime
from typing import List, Dict, Any, Optional
from core.config import DB_PATH

from contextlib import contextmanager

class MemoryManager:
    """
    Manages both Short-Term Memory (session conversation buffer)
    and Long-Term Memory (SQLite persistent history, user preferences, frequent topics).
    """

    def __init__(self, db_path=DB_PATH):
        self.db_path = str(db_path)
        self._init_db()

    @contextmanager
    def _get_connection(self):
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
        finally:
            conn.close()

    def _init_db(self):
        with self._get_connection() as conn:
            cursor = conn.cursor()
            # Sessions table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)
            # Messages table (Short-Term & Multi-turn persistence)
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    mode TEXT,
                    sources TEXT,
                    agent_trace TEXT,
                    timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (session_id) REFERENCES sessions (session_id) ON DELETE CASCADE
                )
            """)
            # Long-term User Preferences table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS user_preferences (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)
            # Long-term Topics table (frequently discussed topics)
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS topic_frequency (
                    topic TEXT PRIMARY KEY,
                    mention_count INTEGER DEFAULT 1,
                    last_mentioned TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)
            conn.commit()

    # -------------------------------------------------------------
    # Session Management
    # -------------------------------------------------------------
    def create_session(self, session_id: str, title: str = "New Conversation") -> str:
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT OR IGNORE INTO sessions (session_id, title, updated_at)
                VALUES (?, ?, CURRENT_TIMESTAMP)
            """, (session_id, title))
            conn.commit()
        return session_id

    def list_sessions(self) -> List[Dict[str, Any]]:
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT session_id, title, created_at, updated_at
                FROM sessions
                ORDER BY updated_at DESC
            """)
            return [dict(row) for row in cursor.fetchall()]

    def update_session_title(self, session_id: str, title: str):
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                UPDATE sessions SET title = ?, updated_at = CURRENT_TIMESTAMP
                WHERE session_id = ?
            """, (title, session_id))
            conn.commit()

    def delete_session(self, session_id: str):
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("DELETE FROM messages WHERE session_id = ?", (session_id,))
            cursor.execute("DELETE FROM sessions WHERE session_id = ?", (session_id,))
            conn.commit()

    # -------------------------------------------------------------
    # Message History (Short-Term Memory / Multi-Turn Context)
    # -------------------------------------------------------------
    def save_message(
        self,
        session_id: str,
        role: str,
        content: str,
        mode: Optional[str] = None,
        sources: Optional[List[Dict[str, Any]]] = None,
        agent_trace: Optional[Dict[str, Any]] = None
    ):
        self.create_session(session_id)
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT INTO messages (session_id, role, content, mode, sources, agent_trace)
                VALUES (?, ?, ?, ?, ?, ?)
            """, (
                session_id,
                role,
                content,
                mode,
                json.dumps(sources or []),
                json.dumps(agent_trace or {})
            ))
            cursor.execute("""
                UPDATE sessions SET updated_at = CURRENT_TIMESTAMP WHERE session_id = ?
            """, (session_id,))
            conn.commit()

        # Update long-term topic frequencies if user message
        if role == "user":
            self._extract_and_update_topics(content)

    def get_messages(self, session_id: str, limit: int = 50) -> List[Dict[str, Any]]:
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT role, content, mode, sources, agent_trace, timestamp
                FROM messages
                WHERE session_id = ?
                ORDER BY id ASC
                LIMIT ?
            """, (session_id, limit))
            rows = cursor.fetchall()
            messages = []
            for r in rows:
                msg = dict(r)
                msg["sources"] = json.loads(msg["sources"]) if msg["sources"] else []
                msg["agent_trace"] = json.loads(msg["agent_trace"]) if msg["agent_trace"] else {}
                messages.append(msg)
            return messages

    def get_context_for_prompt(self, session_id: str, max_turns: int = 5) -> str:
        """
        Returns the last max_turns of dialogue to inject into the LLM prompt
        for short-term context awareness and pronoun resolution.
        """
        messages = self.get_messages(session_id, limit=max_turns * 2)
        if not messages:
            return ""
        
        # Take last N turns
        recent = messages[-max_turns * 2:]
        history_lines = []
        for m in recent:
            prefix = "User" if m["role"] == "user" else "Assistant"
            history_lines.append(f"{prefix}: {m['content']}")
        return "\n".join(history_lines)

    # -------------------------------------------------------------
    # Long-Term Memory: User Preferences & Topics
    # -------------------------------------------------------------
    def set_user_preference(self, key: str, value: str):
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT INTO user_preferences (key, value, updated_at)
                VALUES (?, ?, CURRENT_TIMESTAMP)
                ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = CURRENT_TIMESTAMP
            """, (key, value))
            conn.commit()

    def get_user_preferences(self) -> Dict[str, str]:
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT key, value FROM user_preferences")
            return {row["key"]: row["value"] for row in cursor.fetchall()}

    def _extract_and_update_topics(self, text: str):
        """
        Lightweight entity & topic extractor for Long-Term Memory tracking.
        Finds key noun phrases / tech terms.
        """
        keywords = re.findall(r"\b[A-Z][a-zA-Z0-9_\-\.\+]{2,}\b|\b(?:AI|LLM|RAG|LangGraph|Python|Chroma|Vector|DuckDuckGo|Streamlit|Leave|Onboarding|Policy|Security|Docker|API)\b", text, re.IGNORECASE)
        stopwords = {"What", "Who", "Where", "When", "Why", "How", "Tell", "Explain", "Does", "This", "That", "The", "Can", "Could", "Should"}
        
        filtered = [k.capitalize() for k in keywords if k.capitalize() not in stopwords and len(k) > 2]
        
        if not filtered:
            return

        with self._get_connection() as conn:
            cursor = conn.cursor()
            for topic in set(filtered):
                cursor.execute("""
                    INSERT INTO topic_frequency (topic, mention_count, last_mentioned)
                    VALUES (?, 1, CURRENT_TIMESTAMP)
                    ON CONFLICT(topic) DO UPDATE SET
                        mention_count = mention_count + 1,
                        last_mentioned = CURRENT_TIMESTAMP
                """, (topic,))
            conn.commit()

    def get_frequently_discussed_topics(self, limit: int = 8) -> List[Dict[str, Any]]:
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT topic, mention_count, last_mentioned
                FROM topic_frequency
                ORDER BY mention_count DESC, last_mentioned DESC
                LIMIT ?
            """, (limit,))
            return [dict(row) for row in cursor.fetchall()]
