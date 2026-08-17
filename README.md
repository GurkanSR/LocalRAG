# In-Process Local RAG AI Assistant

Harici bir sunucu/servis (Ollama, LM Studio, API vb.) **kullanmadan**, LLM ve Embedding modellerini
**doğrudan Python çalışma zamanı içinde (in-process)** yükleyip çalıştıran, %100 yerel RAG asistanı.

## Mimari

```
Doküman (.md/.txt/.pdf/.docx/.pptx/.csv/.html) ──► Chunking ──► Embedding (sentence-transformers, in-process PyTorch)
                                        │
                                        ▼
                          SQLite (embedded, binary float32 BLOB vektörler)
                                        │
Kullanıcı Sorusu ──► Query Embedding ──► NumPy vectorized Cosine Similarity (Top-K)
                                        │
                                        ▼
                   Threshold Guardrail ──► GGUF LLM (llama-cpp-python, in-process)
                                        │
                                        ▼
                          Kaynak alıntılı (citations) yanıt
```

| Katman | Teknoloji | Çalışma Şekli |
|---|---|---|
| Embedding | `intfloat/multilingual-e5-small` (sentence-transformers) | In-process, CPU (VRAM çakışması yok) |
| LLM | `Qwen2.5-3B-Instruct` Q4_K_M GGUF (llama-cpp-python) | In-process, CPU / opsiyonel GPU offload |
| Vektör DB | SQLite (tek dosya, gömülü) + NumPy matris araması | In-process |
| Arayüz | CLI + Streamlit | Yerel |

## Kurulum

```powershell
.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# llama-cpp-python icin hazir derlenmis (prebuilt) CPU wheel:
pip install llama-cpp-python --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu
```

**GPU (CUDA) offload istenirse:**

```powershell
pip install llama-cpp-python --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cu124 --force-reinstall
$env:RAG_N_GPU_LAYERS = "-1"   # tum katmanlari GPU'ya tasi
```

Model ağırlıkları ilk çalıştırmada `models/` klasörüne bir defalık indirilir; sonrası tamamen çevrimdışıdır.

## Çalıştırma

```powershell
python main.py --rebuild --test    # Dizinle + otomatik test paketi
python main.py                     # Etkileşimli CLI
python main.py --query "RAG nedir?"
python main.py --gui               # Streamlit web arayüzü
```

## Guardrail

- Benzerlik eşiğini (`DEFAULT_RELEVANCE_THRESHOLD`, varsayılan 0.78) geçen bağlam yoksa LLM hiç çağrılmaz
  ve sistem kesin olarak şu yanıtı verir: **"Bu bilgi dokümanlarda bulunamadı."**
- System prompt modeli yalnızca verilen bağlamı kullanmaya ve kaynak (citation) göstermeye zorlar.

## Yapılandırma

Tüm ayarlar `config.py` içindedir: model kimlikleri, `n_ctx`, `max_tokens`, `temperature`,
Top-K, benzerlik eşiği, bağlam karakter bütçesi ve GPU katman sayısı (`RAG_N_GPU_LAYERS` ortam değişkeni).
