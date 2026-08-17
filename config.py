"""
Centralized configuration for the fully In-Process Local RAG Engine.

All models run inside the Python process itself:
- Embedding : sentence-transformers (PyTorch, in-process)
- LLM       : llama-cpp-python (GGUF, in-process)
- Vector DB : SQLite (embedded, single file) + NumPy vectorized cosine similarity
"""

import os
from pathlib import Path

# ----------------------------------------------------------------------
# Paths
# ----------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "rag_data.sqlite3"
DOCUMENTS_DIR = BASE_DIR / "documents"
MODELS_DIR = BASE_DIR / "models"  # Model ağırlıklarının indirildiği yerel klasör

# ----------------------------------------------------------------------
# Embedding model (sentence-transformers, in-process PyTorch)
# ----------------------------------------------------------------------
# multilingual-e5-small: Türkçe dahil 100+ dil, 384 boyut, ~120 MB.
# E5 ailesi "query: " / "passage: " önekleri ile en iyi sonucu verir.
EMBEDDING_MODEL_ID = "intfloat/multilingual-e5-small"
EMBEDDING_DEVICE = os.environ.get("RAG_EMBEDDING_DEVICE", "cpu")  # LLM ile VRAM çakışmasını önlemek için varsayılan CPU
EMBEDDING_QUERY_PREFIX = "query: "
EMBEDDING_PASSAGE_PREFIX = "passage: "

# ----------------------------------------------------------------------
# LLM (llama-cpp-python, GGUF, in-process)
# ----------------------------------------------------------------------
# Qwen2.5-3B-Instruct: Türkçe desteği güçlü, Q4_K_M quantize ~2.0 GB.
LLM_GGUF_REPO_ID = "bartowski/Qwen2.5-3B-Instruct-GGUF"
LLM_GGUF_FILENAME = "Qwen2.5-3B-Instruct-Q4_K_M.gguf"

# Inference parametreleri
LLM_N_CTX = 4096            # context window (n_ctx)
LLM_MAX_NEW_TOKENS = 512    # max_tokens / max_new_tokens
LLM_TEMPERATURE = 0.2       # düşük sıcaklık -> bağlama sadık, deterministik yanıt
LLM_TOP_P = 0.9
# GPU katman offload: 0 = tamamen CPU. CUDA destekli llama-cpp-python kuruluysa
# RAG_N_GPU_LAYERS=-1 ortam değişkeni ile tüm katmanlar GPU'ya taşınabilir.
LLM_N_GPU_LAYERS = int(os.environ.get("RAG_N_GPU_LAYERS", "0"))
LLM_N_THREADS = os.cpu_count() or 4

# ----------------------------------------------------------------------
# RAG hyperparameters
# ----------------------------------------------------------------------
DEFAULT_TOP_K = 3
DEFAULT_RELEVANCE_THRESHOLD = 0.78  # E5 cosine skorları 0.7-1.0 bandında yoğunlaşır
DEFAULT_CHUNK_MAX_PARAGRAPHS = 2
MAX_CONTEXT_CHAR_LIMIT = 4000       # n_ctx aşımını önlemek için bağlam karakter bütçesi

# ----------------------------------------------------------------------
# Guardrail
# ----------------------------------------------------------------------
NOT_FOUND_RESPONSE = "Bu bilgi dokümanlarda bulunamadı."

SYSTEM_PROMPT = (
    "Sen tamamen yerel ve çevrimdışı (in-process) çalışan güvenilir bir RAG asistanısın.\n"
    "KURALLAR:\n"
    "1. Yalnızca sana sağlanan 'BAĞLAM' içerisindeki bilgileri kullanarak cevap ver.\n"
    "2. Bağlam dışındaki bilgileri kullanma, tahmin yürütme ve uydurma yapma.\n"
    "3. Cevap bağlamda açıkça yer almıyorsa KESİNLİKLE sadece şu cümleyi söyle: 'Bu bilgi dokümanlarda bulunamadı.'\n"
    "4. Cevabında yararlandığın kaynakları [Kaynak X: dosya_adi] formatında referans ver.\n"
    "5. Yanıtın doğrudan, net ve Türkçe olsun."
)
