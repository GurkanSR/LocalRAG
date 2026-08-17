# In-Process Yerel Model Mimarisi
In-process (gömülü) model mimarisi, LLM ve Embedding modellerinin harici bir HTTP servisi (Ollama, LM Studio vb.)
olmadan doğrudan Python çalışma zamanında (Foundry Local, ONNX GenAI veya PyTorch) bellek ve GPU üzerinde çalıştırılmasıdır.
Bu yöntem sıfır ağ gecikmesi, tam veri gizliliği ve tek bir bağımsız Python paketi olarak dağıtılabilirlik avantajı sunar.
