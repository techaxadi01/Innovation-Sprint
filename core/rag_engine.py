import hashlib
import json
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple

import numpy as np
from scipy.sparse import csr_matrix, spdiags
from sklearn.feature_extraction.text import TfidfTransformer, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from core.config import (
    DB_PATH,
    DOCS_DIR,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    TOP_K_RETRIEVAL,
    MIN_RELEVANCE_SCORE,
)


class DocumentChunk:
    def __init__(
        self,
        doc_name: str,
        chunk_id: int,
        content: str,
        metadata: Optional[Dict[str, Any]] = None,
    ):
        self.doc_name = doc_name
        self.chunk_id = chunk_id
        self.content = content
        self.metadata = metadata or {}

    def to_dict(self) -> Dict[str, Any]:
        return {
            "doc_name": self.doc_name,
            "chunk_id": self.chunk_id,
            "content": self.content,
            "metadata": self.metadata,
        }


class EnterpriseRAGEngine:
    """
    SQLite-backed Enterprise RAG Engine supporting TXT, PDF, and DOCX ingestion,
    chunking, persistent TF-IDF vector storage, sub-second cosine retrieval,
    and citation tracking.
    """

    def __init__(self, docs_dir: Path = DOCS_DIR, db_path: Path = DB_PATH):
        self.docs_dir = Path(docs_dir)
        self.db_path = Path(db_path)
        self.chunks: List[DocumentChunk] = []
        self.vectorizer: Optional[TfidfVectorizer] = None
        self.tfidf_matrix: Optional[csr_matrix] = None
        self.indexed_files: List[str] = []
        self.last_indexed_time: Optional[float] = None

        self._init_db()
        if not self._is_index_current() or not self._load_from_db():
            self.reindex_all()

    @contextmanager
    def _get_connection(self):
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        try:
            yield conn
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS rag_documents (
                    doc_name TEXT PRIMARY KEY,
                    file_hash TEXT NOT NULL,
                    chunk_count INTEGER NOT NULL,
                    indexed_at REAL NOT NULL
                )
            """)
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS rag_chunks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    doc_name TEXT NOT NULL,
                    chunk_id INTEGER NOT NULL,
                    content TEXT NOT NULL,
                    metadata TEXT NOT NULL,
                    vector_json TEXT NOT NULL,
                    FOREIGN KEY (doc_name) REFERENCES rag_documents (doc_name) ON DELETE CASCADE
                )
            """)
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS rag_index_meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                )
            """)
            conn.commit()

    def _file_sha256(self, file_path: Path) -> str:
        digest = hashlib.sha256()
        with open(file_path, "rb") as f:
            for block in iter(lambda: f.read(8192), b""):
                digest.update(block)
        return digest.hexdigest()

    def _current_document_hashes(self) -> Dict[str, str]:
        hashes: Dict[str, str] = {}
        if self.docs_dir.exists():
            for f in sorted(self.docs_dir.iterdir()):
                if f.is_file() and f.suffix.lower() in [".txt", ".md", ".pdf", ".docx"]:
                    hashes[f.name] = self._file_sha256(f)
        return hashes

    def _is_index_current(self) -> bool:
        disk_hashes = self._current_document_hashes()
        with self._get_connection() as conn:
            rows = conn.execute("SELECT doc_name, file_hash FROM rag_documents").fetchall()
            db_hashes = {r["doc_name"]: r["file_hash"] for r in rows}
            meta = conn.execute(
                "SELECT value FROM rag_index_meta WHERE key = 'tfidf_state'"
            ).fetchone()
        if not disk_hashes:
            return not db_hashes
        return db_hashes == disk_hashes and meta is not None

    def _build_vectorizer_from_state(self, state: Dict[str, Any]) -> TfidfVectorizer:
        vocab = {term: int(idx) for term, idx in state["vocabulary"].items()}
        idf = np.asarray(state["idf"], dtype=np.float64)
        vectorizer = TfidfVectorizer(
            ngram_range=tuple(state.get("ngram_range", [1, 2])),
            stop_words="english",
            sublinear_tf=True,
            vocabulary=vocab,
        )
        transformer = TfidfTransformer(
            norm=vectorizer.norm,
            use_idf=vectorizer.use_idf,
            smooth_idf=vectorizer.smooth_idf,
            sublinear_tf=vectorizer.sublinear_tf,
        )
        transformer.idf_ = idf
        transformer._idf_diag = spdiags(idf, diags=0, m=len(idf), n=len(idf), format="csr")
        vectorizer._tfidf = transformer
        vectorizer.fixed_vocabulary_ = True
        return vectorizer

    def _load_from_db(self) -> bool:
        with self._get_connection() as conn:
            doc_rows = conn.execute(
                "SELECT doc_name, indexed_at FROM rag_documents ORDER BY doc_name ASC"
            ).fetchall()
            chunk_rows = conn.execute(
                "SELECT doc_name, chunk_id, content, metadata, vector_json FROM rag_chunks ORDER BY id ASC"
            ).fetchall()
            meta_rows = conn.execute("SELECT key, value FROM rag_index_meta").fetchall()

        meta = {r["key"]: r["value"] for r in meta_rows}
        if not doc_rows:
            self.chunks = []
            self.indexed_files = []
            self.vectorizer = None
            self.tfidf_matrix = None
            self.last_indexed_time = float(meta["last_indexed_time"]) if "last_indexed_time" in meta else None
            return True

        if "tfidf_state" not in meta or not chunk_rows:
            return False

        state = json.loads(meta["tfidf_state"])
        vocab_size = len(state["vocabulary"])
        rows_idx: List[int] = []
        cols_idx: List[int] = []
        data_vals: List[float] = []
        chunks: List[DocumentChunk] = []

        for row_num, r in enumerate(chunk_rows):
            metadata = json.loads(r["metadata"]) if r["metadata"] else {}
            chunks.append(DocumentChunk(r["doc_name"], r["chunk_id"], r["content"], metadata))
            vec = json.loads(r["vector_json"])
            for col, val in zip(vec["indices"], vec["values"]):
                rows_idx.append(row_num)
                cols_idx.append(col)
                data_vals.append(val)

        self.chunks = chunks
        self.indexed_files = [r["doc_name"] for r in doc_rows]
        self.vectorizer = self._build_vectorizer_from_state(state)
        self.tfidf_matrix = csr_matrix(
            (data_vals, (rows_idx, cols_idx)),
            shape=(len(chunks), vocab_size),
            dtype=np.float64,
        )
        self.last_indexed_time = float(meta.get("last_indexed_time", time.time()))
        return True

    def parse_file(self, file_path: Path) -> str:
        suffix = file_path.suffix.lower()
        if suffix in [".txt", ".md"]:
            with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                return f.read()
        elif suffix == ".pdf":
            try:
                import pypdf
                reader = pypdf.PdfReader(str(file_path))
                return "\n".join(p.extract_text() or "" for p in reader.pages)
            except Exception as e:
                return f"Error reading PDF {file_path.name}: {e}"
        elif suffix in [".docx", ".doc"]:
            try:
                import docx
                doc = docx.Document(str(file_path))
                return "\n".join(p.text for p in doc.paragraphs if p.text.strip())
            except Exception as e:
                return f"Error reading DOCX {file_path.name}: {e}"
        return ""

    def chunk_text(
        self,
        text: str,
        doc_name: str,
        chunk_size: int = CHUNK_SIZE,
        overlap: int = CHUNK_OVERLAP,
    ) -> List[DocumentChunk]:
        if not text.strip():
            return []

        paragraphs = text.split("\n\n")
        chunks: List[DocumentChunk] = []
        current_chunk: List[str] = []
        current_len = 0
        chunk_idx = 1

        for para in paragraphs:
            para = para.strip()
            if not para:
                continue

            para_len = len(para)
            if current_len + para_len > chunk_size and current_chunk:
                chunks.append(DocumentChunk(doc_name, chunk_idx, "\n\n".join(current_chunk)))
                chunk_idx += 1

                if overlap > 0 and len(current_chunk[-1]) < overlap:
                    current_chunk = [current_chunk[-1], para]
                    current_len = len(current_chunk[0]) + para_len
                else:
                    current_chunk = [para]
                    current_len = para_len
            else:
                current_chunk.append(para)
                current_len += para_len

        if current_chunk:
            chunks.append(DocumentChunk(doc_name, chunk_idx, "\n\n".join(current_chunk)))

        return chunks

    def reindex_all(self) -> int:
        all_chunks: List[DocumentChunk] = []
        doc_records: List[Tuple[str, str, int]] = []
        indexed_files: List[str] = []

        if self.docs_dir.exists():
            for f in sorted(self.docs_dir.iterdir()):
                if f.is_file() and f.suffix.lower() in [".txt", ".md", ".pdf", ".docx"]:
                    raw_text = self.parse_file(f)
                    file_chunks = self.chunk_text(raw_text, doc_name=f.name)
                    all_chunks.extend(file_chunks)
                    indexed_files.append(f.name)
                    doc_records.append((f.name, self._file_sha256(f), len(file_chunks)))

        now_ts = time.time()
        self.chunks = all_chunks
        self.indexed_files = indexed_files
        self.last_indexed_time = now_ts

        if self.chunks:
            corpus = [c.content for c in self.chunks]
            self.vectorizer = TfidfVectorizer(
                ngram_range=(1, 2),
                stop_words="english",
                sublinear_tf=True,
            )
            self.tfidf_matrix = self.vectorizer.fit_transform(corpus)
            tfidf_state = {
                "vocabulary": {term: int(idx) for term, idx in self.vectorizer.vocabulary_.items()},
                "idf": self.vectorizer.idf_.tolist(),
                "ngram_range": [1, 2],
            }
        else:
            self.vectorizer = None
            self.tfidf_matrix = None
            tfidf_state = None

        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("DELETE FROM rag_chunks")
            cursor.execute("DELETE FROM rag_documents")
            cursor.execute("DELETE FROM rag_index_meta")

            for doc_name, file_hash, chunk_count in doc_records:
                cursor.execute(
                    """
                    INSERT INTO rag_documents (doc_name, file_hash, chunk_count, indexed_at)
                    VALUES (?, ?, ?, ?)
                    """,
                    (doc_name, file_hash, chunk_count, now_ts),
                )

            if self.chunks and self.tfidf_matrix is not None:
                for row_num, chunk in enumerate(self.chunks):
                    row = self.tfidf_matrix.getrow(row_num)
                    vec_json = json.dumps(
                        {
                            "indices": row.indices.tolist(),
                            "values": [round(float(v), 8) for v in row.data.tolist()],
                        }
                    )
                    cursor.execute(
                        """
                        INSERT INTO rag_chunks (doc_name, chunk_id, content, metadata, vector_json)
                        VALUES (?, ?, ?, ?, ?)
                        """,
                        (
                            chunk.doc_name,
                            chunk.chunk_id,
                            chunk.content,
                            json.dumps(chunk.metadata),
                            vec_json,
                        ),
                    )
                cursor.execute(
                    "INSERT INTO rag_index_meta (key, value) VALUES ('tfidf_state', ?)",
                    (json.dumps(tfidf_state),),
                )

            cursor.execute(
                "INSERT INTO rag_index_meta (key, value) VALUES ('last_indexed_time', ?)",
                (str(now_ts),),
            )
            conn.commit()

        return len(self.chunks)

    def add_uploaded_file(self, filename: str, content_bytes: bytes) -> Tuple[bool, str]:
        try:
            dest_path = self.docs_dir / filename
            with open(dest_path, "wb") as f:
                f.write(content_bytes)
            self.reindex_all()
            return True, f"Successfully uploaded and indexed '{filename}'"
        except Exception as e:
            return False, f"Failed to upload '{filename}': {str(e)}"

    def delete_document(self, filename: str) -> bool:
        dest_path = self.docs_dir / filename
        if dest_path.exists():
            dest_path.unlink()
            self.reindex_all()
            return True
        return False

    def retrieve(self, query: str, top_k: int = TOP_K_RETRIEVAL) -> Dict[str, Any]:
        start = time.time()

        if not self.chunks or self.vectorizer is None or self.tfidf_matrix is None:
            return {
                "chunks": [],
                "formatted_context": "No enterprise documents are currently indexed.",
                "is_grounded": False,
                "latency": round(time.time() - start, 4),
                "top_score": 0.0,
            }

        try:
            query_vec = self.vectorizer.transform([query])
            scores = cosine_similarity(query_vec, self.tfidf_matrix)[0]
            ranked_indices = np.argsort(scores)[::-1][:top_k]

            retrieved_chunks = []
            for idx in ranked_indices:
                score = float(scores[idx])
                chunk = self.chunks[idx]
                retrieved_chunks.append(
                    {
                        "doc_name": chunk.doc_name,
                        "chunk_id": chunk.chunk_id,
                        "score": round(score, 3),
                        "content": chunk.content,
                    }
                )

            top_score = retrieved_chunks[0]["score"] if retrieved_chunks else 0.0
            is_grounded = top_score >= MIN_RELEVANCE_SCORE

            context_blocks = [
                f"--- DOCUMENT CHUNK {i} ---\n"
                f"Source: {c['doc_name']} (Chunk ID: {c['chunk_id']}, Similarity Score: {c['score']})\n"
                f"Content:\n{c['content']}"
                for i, c in enumerate(retrieved_chunks, 1)
            ]

            return {
                "chunks": retrieved_chunks,
                "formatted_context": "\n\n".join(context_blocks),
                "is_grounded": is_grounded,
                "latency": round(time.time() - start, 4),
                "top_score": top_score,
            }
        except Exception as e:
            return {
                "chunks": [],
                "formatted_context": f"Error during retrieval: {str(e)}",
                "is_grounded": False,
                "latency": round(time.time() - start, 4),
                "top_score": 0.0,
            }

    def get_stats(self) -> Dict[str, Any]:
        return {
            "total_documents": len(self.indexed_files),
            "total_chunks": len(self.chunks),
            "files": self.indexed_files,
            "last_indexed": self.last_indexed_time,
            "storage_backend": "SQLite",
            "db_path": str(self.db_path),
        }
