import os
import time
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from core.config import DOCS_DIR, CHUNK_SIZE, CHUNK_OVERLAP, TOP_K_RETRIEVAL, MIN_RELEVANCE_SCORE

class DocumentChunk:
    def __init__(self, doc_name: str, chunk_id: int, content: str, metadata: Optional[Dict[str, Any]] = None):
        self.doc_name = doc_name
        self.chunk_id = chunk_id
        self.content = content
        self.metadata = metadata or {}

    def to_dict(self) -> Dict[str, Any]:
        return {
            "doc_name": self.doc_name,
            "chunk_id": self.chunk_id,
            "content": self.content,
            "metadata": self.metadata
        }

class EnterpriseRAGEngine:
    """
    Enterprise RAG Engine supporting TXT, PDF, and DOCX document ingestion,
    chunking, vector indexing, sub-second semantic retrieval, and citation tracking.
    """

    def __init__(self, docs_dir: Path = DOCS_DIR):
        self.docs_dir = Path(docs_dir)
        self.chunks: List[DocumentChunk] = []
        self.vectorizer: Optional[TfidfVectorizer] = None
        self.tfidf_matrix = None
        self.indexed_files: List[str] = []
        self.last_indexed_time: Optional[float] = None
        
        # Automatically index documents on startup
        self.reindex_all()

    # -------------------------------------------------------------
    # Document Parsing
    # -------------------------------------------------------------
    def parse_file(self, file_path: Path) -> str:
        suffix = file_path.suffix.lower()
        if suffix in [".txt", ".md"]:
            with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                return f.read()
        elif suffix == ".pdf":
            try:
                import pypdf
                reader = pypdf.PdfReader(str(file_path))
                text = []
                for p in reader.pages:
                    text.append(p.extract_text() or "")
                return "\n".join(text)
            except Exception as e:
                return f"Error reading PDF {file_path.name}: {e}"
        elif suffix in [".docx", ".doc"]:
            try:
                import docx
                doc = docx.Document(str(file_path))
                return "\n".join([p.text for p in doc.paragraphs if p.text.strip()])
            except Exception as e:
                return f"Error reading DOCX {file_path.name}: {e}"
        return ""

    def chunk_text(self, text: str, doc_name: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> List[DocumentChunk]:
        """
        Splits text into overlapping chunks, preserving sentence boundaries where possible.
        """
        if not text.strip():
            return []

        paragraphs = text.split("\n\n")
        chunks = []
        current_chunk = []
        current_len = 0
        chunk_idx = 1

        for para in paragraphs:
            para = para.strip()
            if not para:
                continue
            
            para_len = len(para)
            if current_len + para_len > chunk_size and current_chunk:
                chunk_str = "\n\n".join(current_chunk)
                chunks.append(DocumentChunk(doc_name, chunk_idx, chunk_str))
                chunk_idx += 1
                
                # Keep overlap from previous paragraph if reasonable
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
            chunk_str = "\n\n".join(current_chunk)
            chunks.append(DocumentChunk(doc_name, chunk_idx, chunk_str))

        return chunks

    # -------------------------------------------------------------
    # Vector Indexing
    # -------------------------------------------------------------
    def reindex_all(self) -> int:
        """
        Reindexes all documents in DOCS_DIR into the vector store.
        """
        start = time.time()
        all_chunks: List[DocumentChunk] = []
        indexed_files = []

        if self.docs_dir.exists():
            for f in self.docs_dir.iterdir():
                if f.is_file() and f.suffix.lower() in [".txt", ".md", ".pdf", ".docx"]:
                    raw_text = self.parse_file(f)
                    file_chunks = self.chunk_text(raw_text, doc_name=f.name)
                    all_chunks.extend(file_chunks)
                    indexed_files.append(f.name)

        self.chunks = all_chunks
        self.indexed_files = sorted(indexed_files)

        if self.chunks:
            corpus = [c.content for c in self.chunks]
            # Use ngram range (1, 2) with sublinear term-frequency scaling
            self.vectorizer = TfidfVectorizer(
                ngram_range=(1, 2),
                stop_words="english",
                sublinear_tf=True
            )
            self.tfidf_matrix = self.vectorizer.fit_transform(corpus)
        else:
            self.vectorizer = None
            self.tfidf_matrix = None

        self.last_indexed_time = time.time()
        return len(self.chunks)

    def add_uploaded_file(self, filename: str, content_bytes: bytes) -> Tuple[bool, str]:
        """
        Saves an uploaded file to data/documents and triggers reindexing.
        """
        try:
            dest_path = self.docs_dir / filename
            with open(dest_path, "wb") as f:
                f.write(content_bytes)
            self.reindex_all()
            return True, f"Successfully uploaded and indexed '{filename}'"
        except Exception as e:
            return False, f"Failed to upload '{filename}': {str(e)}"

    def delete_document(self, filename: str) -> bool:
        """
        Deletes a document from data/documents and reindexes.
        """
        dest_path = self.docs_dir / filename
        if dest_path.exists():
            dest_path.unlink()
            self.reindex_all()
            return True
        return False

    # -------------------------------------------------------------
    # Vector Retrieval & Strict Grounding
    # -------------------------------------------------------------
    def retrieve(self, query: str, top_k: int = TOP_K_RETRIEVAL) -> Dict[str, Any]:
        """
        Retrieves top_k most relevant chunks for query.
        Returns:
        - 'chunks': list of retrieved chunk dicts with doc_name, chunk_id, score, content
        - 'formatted_context': string of retrieved passages
        - 'is_grounded': bool indicating if relevance exceeds minimum threshold
        - 'latency': retrieval time in seconds (< 1s target)
        """
        start = time.time()

        if not self.chunks or self.vectorizer is None or self.tfidf_matrix is None:
            return {
                "chunks": [],
                "formatted_context": "No enterprise documents are currently indexed.",
                "is_grounded": False,
                "latency": round(time.time() - start, 4),
                "top_score": 0.0
            }

        try:
            query_vec = self.vectorizer.transform([query])
            scores = cosine_similarity(query_vec, self.tfidf_matrix)[0]

            # Get indices sorted by score descending
            ranked_indices = np.argsort(scores)[::-1][:top_k]
            retrieved_chunks = []

            for idx in ranked_indices:
                score = float(scores[idx])
                chunk = self.chunks[idx]
                retrieved_chunks.append({
                    "doc_name": chunk.doc_name,
                    "chunk_id": chunk.chunk_id,
                    "score": round(score, 3),
                    "content": chunk.content
                })

            top_score = retrieved_chunks[0]["score"] if retrieved_chunks else 0.0
            is_grounded = top_score >= MIN_RELEVANCE_SCORE

            # Build formatted context
            context_blocks = []
            for i, c in enumerate(retrieved_chunks, 1):
                context_blocks.append(
                    f"--- DOCUMENT CHUNK {i} ---\n"
                    f"Source: {c['doc_name']} (Chunk ID: {c['chunk_id']}, Similarity Score: {c['score']})\n"
                    f"Content:\n{c['content']}"
                )
            formatted_context = "\n\n".join(context_blocks)

            return {
                "chunks": retrieved_chunks,
                "formatted_context": formatted_context,
                "is_grounded": is_grounded,
                "latency": round(time.time() - start, 4),
                "top_score": top_score
            }
        except Exception as e:
            return {
                "chunks": [],
                "formatted_context": f"Error during retrieval: {str(e)}",
                "is_grounded": False,
                "latency": round(time.time() - start, 4),
                "top_score": 0.0
            }

    def get_stats(self) -> Dict[str, Any]:
        return {
            "total_documents": len(self.indexed_files),
            "total_chunks": len(self.chunks),
            "files": self.indexed_files,
            "last_indexed": self.last_indexed_time
        }
