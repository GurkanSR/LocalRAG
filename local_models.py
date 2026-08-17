"""
In-Process Local Model Manager.

Loads and runs both the embedding model (sentence-transformers / PyTorch) and the
LLM (llama-cpp-python / GGUF) directly inside the current Python process.
No external server, no HTTP API, no separate runtime.

Memory management strategy:
- Embedding model runs on CPU by default so it never competes with the LLM for VRAM.
- Models are lazy-loaded on first use and cached for the process lifetime.
- unload_all() releases weights, runs garbage collection, and empties the CUDA cache.
"""

import gc
import sys
from typing import Any, Dict, List, Optional

import numpy as np

from config import (
    MODELS_DIR,
    EMBEDDING_MODEL_ID,
    EMBEDDING_DEVICE,
    EMBEDDING_QUERY_PREFIX,
    EMBEDDING_PASSAGE_PREFIX,
    LLM_GGUF_REPO_ID,
    LLM_GGUF_FILENAME,
    LLM_N_CTX,
    LLM_MAX_NEW_TOKENS,
    LLM_TEMPERATURE,
    LLM_TOP_P,
    LLM_N_GPU_LAYERS,
    LLM_N_THREADS,
)


def safe_print(*args, **kwargs) -> None:
    """Prints without raising UnicodeEncodeError on legacy Windows consoles."""
    try:
        print(*args, **kwargs)
    except Exception:
        try:
            encoding = getattr(sys.stdout, "encoding", "ascii") or "ascii"
            clean = [str(a).encode(encoding, errors="replace").decode(encoding, errors="replace") for a in args]
            print(*clean, **kwargs)
        except Exception:
            pass


class LocalModelManager:
    """Owns the lifecycle of all in-process models (load, inference, unload)."""

    def __init__(self):
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        self._embedder: Optional[Any] = None  # sentence_transformers.SentenceTransformer
        self._llm: Optional[Any] = None       # llama_cpp.Llama

    # ------------------------------------------------------------------
    # Embedding model (sentence-transformers, in-process)
    # ------------------------------------------------------------------

    def get_embedder(self) -> Any:
        """Lazy-loads the sentence-transformers embedding model in eval mode."""
        if self._embedder is not None:
            return self._embedder

        from sentence_transformers import SentenceTransformer

        safe_print(f"Embedding modeli yükleniyor (in-process, {EMBEDDING_DEVICE}): {EMBEDDING_MODEL_ID}", flush=True)
        embedder = SentenceTransformer(
            EMBEDDING_MODEL_ID,
            device=EMBEDDING_DEVICE,
            cache_folder=str(MODELS_DIR),
        )
        embedder.eval()
        self._embedder = embedder
        safe_print("Embedding modeli hazır.", flush=True)
        return embedder

    def embed_passages(self, texts: List[str]) -> np.ndarray:
        """Embeds document chunks (E5 'passage:' prefix), L2-normalized float32 matrix."""
        embedder = self.get_embedder()
        prefixed = [EMBEDDING_PASSAGE_PREFIX + t for t in texts]
        vectors = embedder.encode(
            prefixed,
            batch_size=16,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype=np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        """Embeds a user query (E5 'query:' prefix), L2-normalized float32 vector."""
        embedder = self.get_embedder()
        vector = embedder.encode(
            [EMBEDDING_QUERY_PREFIX + text],
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return np.asarray(vector[0], dtype=np.float32)

    # ------------------------------------------------------------------
    # LLM (llama-cpp-python, GGUF, in-process)
    # ------------------------------------------------------------------

    def get_llm(self) -> Any:
        """Lazy-loads the GGUF model with llama.cpp; downloads weights once via HF Hub."""
        if self._llm is not None:
            return self._llm

        from llama_cpp import Llama

        safe_print(
            f"LLM yükleniyor (in-process GGUF): {LLM_GGUF_REPO_ID} / {LLM_GGUF_FILENAME}\n"
            f"  n_ctx={LLM_N_CTX}, n_gpu_layers={LLM_N_GPU_LAYERS}, n_threads={LLM_N_THREADS}",
            flush=True,
        )
        # Llama.from_pretrained: dosya yoksa HF Hub'dan indirir, varsa yerelden yükler.
        self._llm = Llama.from_pretrained(
            repo_id=LLM_GGUF_REPO_ID,
            filename=LLM_GGUF_FILENAME,
            local_dir=str(MODELS_DIR),
            n_ctx=LLM_N_CTX,
            n_gpu_layers=LLM_N_GPU_LAYERS,
            n_threads=LLM_N_THREADS,
            verbose=False,
        )
        safe_print("LLM hazır.", flush=True)
        return self._llm

    def chat(self, messages: List[Dict[str, str]]) -> str:
        """
        Runs chat inference using the GGUF model's own chat template
        (llama.cpp applies the template embedded in the GGUF metadata).
        """
        llm = self.get_llm()
        result = llm.create_chat_completion(
            messages=messages,
            max_tokens=LLM_MAX_NEW_TOKENS,
            temperature=LLM_TEMPERATURE,
            top_p=LLM_TOP_P,
        )
        choices = result.get("choices") or []
        if not choices:
            return ""
        return (choices[0].get("message", {}).get("content") or "").strip()

    # ------------------------------------------------------------------
    # Memory cleanup
    # ------------------------------------------------------------------

    def unload_all(self) -> None:
        """Releases model weights, forces GC, and clears the CUDA cache if present."""
        if self._llm is not None:
            try:
                self._llm.close()
            except Exception:
                pass
            self._llm = None
            safe_print("LLM bellekten boşaltıldı.", flush=True)

        if self._embedder is not None:
            self._embedder = None
            safe_print("Embedding modeli bellekten boşaltıldı.", flush=True)

        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
