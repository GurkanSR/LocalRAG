"""
Core In-Process RAG Pipeline.

Chain: Document ingestion -> in-process embedding (sentence-transformers)
-> SQLite binary vector store -> NumPy vectorized cosine retrieval
-> in-process GGUF LLM inference (llama-cpp-python).

No external server, API, or separate runtime is used at any step.
"""

from typing import Any, Dict, List, Optional

import numpy as np

from config import (
    DEFAULT_TOP_K,
    DEFAULT_RELEVANCE_THRESHOLD,
    MAX_CONTEXT_CHAR_LIMIT,
    NOT_FOUND_RESPONSE,
    SYSTEM_PROMPT,
    EMBEDDING_MODEL_ID,
)
from database import DatabaseManager
from ingestion import DocumentItem, split_into_chunks
from local_models import LocalModelManager, safe_print


class LocalRAGPipeline:
    """Fully in-process RAG: local embedding + SQLite vector search + local GGUF LLM."""

    def __init__(self, db_manager: Optional[DatabaseManager] = None):
        self.db_manager = db_manager or DatabaseManager()
        self.models = LocalModelManager()

    # ------------------------------------------------------------------
    # Ingestion / Indexing
    # ------------------------------------------------------------------

    def build_or_rebuild_index(self, documents: List[DocumentItem], reset: bool = True) -> Dict[str, int]:
        """Chunks documents, embeds them in-process, and persists binary vectors to SQLite."""
        self.db_manager.initialize_schema(reset=reset)

        inserted_docs = 0
        inserted_chunks = 0

        for doc in documents:
            doc_id = self.db_manager.upsert_document(
                source_path=doc.source_path,
                source_name=doc.source_name,
                title=doc.title,
                raw_text=doc.raw_text,
                content_hash=doc.content_hash,
            )
            inserted_docs += 1

            chunks = split_into_chunks(doc.raw_text)
            if not chunks:
                continue

            # Toplu embedding: tüm chunk'lar tek batch'te vektörize edilir.
            vectors = self.models.embed_passages(chunks)

            for chunk_idx, (chunk_text, vector) in enumerate(zip(chunks, vectors)):
                self.db_manager.insert_chunk(
                    document_id=doc_id,
                    chunk_index=chunk_idx,
                    chunk_text=chunk_text,
                    embedding_model=EMBEDDING_MODEL_ID,
                    embedding_vector=vector.tolist(),
                )
                inserted_chunks += 1

            safe_print(f"Dizinlendi: {doc.title} ({len(chunks)} chunk)", flush=True)

        return {"documents": inserted_docs, "chunks": inserted_chunks}

    # ------------------------------------------------------------------
    # Vectorized Retrieval (NumPy matrix cosine similarity)
    # ------------------------------------------------------------------

    def retrieve_relevant_chunks(self, query: str, top_k: int = DEFAULT_TOP_K) -> List[Dict[str, Any]]:
        """Embeds the query in-process and ranks all chunks by cosine similarity."""
        data = self.db_manager.load_all_chunks_vectorized()
        records = data["records"]
        matrix = data["matrix"]

        if len(records) == 0 or matrix.size == 0:
            return []

        q_vec = self.models.embed_query(query)

        if matrix.shape[1] != q_vec.shape[0]:
            safe_print(
                "Uyarı: Veritabanındaki vektör boyutu mevcut embedding modeliyle uyuşmuyor. "
                "'--rebuild' ile yeniden dizinleyin.",
                flush=True,
            )
            return []

        # Cosine similarity: (A · q) / (||A|| * ||q||)
        # Embeddings normalize edildiği için pratikte dot product'a eşdeğerdir,
        # ancak eski/normalize edilmemiş kayıtlar için genel formül korunur.
        dot_products = matrix @ q_vec
        matrix_norms = np.linalg.norm(matrix, axis=1)
        q_norm = float(np.linalg.norm(q_vec))

        denominator = matrix_norms * q_norm
        denominator[denominator == 0] = 1e-10

        similarities = dot_products / denominator
        top_indices = np.argsort(similarities)[::-1][:top_k]

        results = []
        for idx in top_indices:
            rec = records[idx].copy()
            rec["score"] = float(similarities[idx])
            results.append(rec)

        return results

    def format_augmented_context(self, chunks: List[Dict[str, Any]]) -> str:
        """Formats retrieved chunks within a character budget to avoid n_ctx overflow."""
        context_blocks = []
        current_len = 0

        for rank, chunk in enumerate(chunks, start=1):
            block = (
                f"[Kaynak {rank}: {chunk['source_name']} (Chunk {chunk['chunk_index']}, Skor: {chunk['score']:.4f})]\n"
                f"Baslik: {chunk['title']}\n"
                f"Icerik: {chunk['chunk_text']}"
            )
            if current_len + len(block) > MAX_CONTEXT_CHAR_LIMIT:
                break
            context_blocks.append(block)
            current_len += len(block)

        return "\n\n".join(context_blocks)

    # ------------------------------------------------------------------
    # Question Answering
    # ------------------------------------------------------------------

    @staticmethod
    def is_greeting(text: str) -> bool:
        """Detects simple greetings so they don't trigger the guardrail path."""
        normalized = "".join(c for c in text.lower().strip() if c.isalnum() or c.isspace())
        tokens = set(normalized.split())
        greetings = {
            "merhaba", "selam", "selamlar", "nasilsin", "nasılsın", "gunaydin", "günaydın",
            "iyi", "gunler", "günler", "hi", "hello", "hey",
        }
        return bool(tokens and tokens.issubset(greetings))

    def answer_question(
        self,
        question: str,
        top_k: int = DEFAULT_TOP_K,
        similarity_threshold: float = DEFAULT_RELEVANCE_THRESHOLD,
    ) -> Dict[str, Any]:
        """
        End-to-end in-process RAG:
        1. Input validation and greeting shortcut
        2. In-process query embedding + vectorized retrieval
        3. Similarity threshold guardrail (NOT_FOUND fallback)
        4. Grounded generation with the local GGUF LLM
        """
        question = (question or "").strip()
        if not question:
            return {"question": question, "answer": "Lütfen bir soru yazın.", "retrieved_chunks": [], "used_chunks": [], "grounded": False}

        if self.is_greeting(question):
            return {
                "question": question,
                "answer": (
                    "Merhaba! Ben tamamen yerel (in-process) çalışan RAG asistanınızım. "
                    "Dokümanlarınız hakkında sorularınızı yanıtlayabilirim."
                ),
                "retrieved_chunks": [],
                "used_chunks": [],
                "grounded": True,
            }

        top_chunks = self.retrieve_relevant_chunks(question, top_k=top_k)
        relevant_chunks = [c for c in top_chunks if c["score"] >= similarity_threshold]

        # Guardrail: yeterli benzerlikte bağlam yoksa modeli hiç çağırma.
        if not relevant_chunks:
            return {
                "question": question,
                "answer": NOT_FOUND_RESPONSE,
                "retrieved_chunks": top_chunks,
                "used_chunks": [],
                "grounded": False,
            }

        context_str = self.format_augmented_context(relevant_chunks)

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"Aşağıdaki BAĞLAM bilgilerini kullanarak soruyu yanıtla.\n\n"
                    f"--- BAĞLAM BAŞLANGICI ---\n{context_str}\n--- BAĞLAM BİTİŞİ ---\n\n"
                    f"Soru: {question}"
                ),
            },
        ]

        try:
            raw_answer = self.models.chat(messages)
        except Exception as err:
            return {
                "question": question,
                "answer": f"Yerel çıkarım sırasında hata: {err}",
                "retrieved_chunks": top_chunks,
                "used_chunks": relevant_chunks,
                "grounded": False,
            }

        if not raw_answer:
            raw_answer = NOT_FOUND_RESPONSE

        return {
            "question": question,
            "answer": raw_answer,
            "retrieved_chunks": top_chunks,
            "used_chunks": relevant_chunks,
            "grounded": True,
        }

    def unload_models(self) -> None:
        """Releases all in-process model memory."""
        self.models.unload_all()


# Geriye dönük uyumluluk: eski import adını koru.
FoundryRAGPipeline = LocalRAGPipeline
