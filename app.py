"""
Streamlit Web Application for In-Process Local RAG Assistant.
"""

import sys

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
if hasattr(sys.stderr, "reconfigure"):
    try:
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import streamlit as st
from config import DOCUMENTS_DIR, DEFAULT_TOP_K, DEFAULT_RELEVANCE_THRESHOLD
from database import DatabaseManager
from ingestion import get_all_documents, seed_demo_documents_to_disk, supported_extensions_list
from rag_pipeline import LocalRAGPipeline

st.set_page_config(
    page_title="In-Process Local RAG",
    page_icon="⚡",
    layout="wide",
)


@st.cache_resource
def get_pipeline():
    db_mgr = DatabaseManager()
    return LocalRAGPipeline(db_manager=db_mgr)


def main():
    st.title("⚡ In-Process Local RAG AI Asistanı")
    st.caption("Harici sunucu/API gerektirmeyen, %100 Python içinde çalışan yerel RAG motoru.")

    pipeline = get_pipeline()
    db_mgr = pipeline.db_manager

    st.sidebar.header("⚙️ Ayarlar")
    top_k = st.sidebar.slider("Top-K Chunk", min_value=1, max_value=8, value=DEFAULT_TOP_K)
    similarity_threshold = st.sidebar.slider(
        "Benzerlik Eşiği (Threshold)", min_value=0.1, max_value=0.9, value=DEFAULT_RELEVANCE_THRESHOLD, step=0.05
    )

    st.sidebar.markdown("---")
    stats = db_mgr.get_stats()
    st.sidebar.metric("Kayıtlı Doküman", stats["documents"])
    st.sidebar.metric("Kayıtlı Chunk", stats["chunks"])

    if st.sidebar.button("🔄 Bilgi Tabanını Yeniden Dizinle"):
        with st.spinner("Dokümanlar işleniyor ve vektörize ediliyor..."):
            docs = get_all_documents(DOCUMENTS_DIR)
            new_stats = pipeline.build_or_rebuild_index(docs, reset=True)
            st.sidebar.success(f"Dizinleme bitti: {new_stats['documents']} doküman, {new_stats['chunks']} chunk.")
            st.rerun()

    if st.sidebar.button("📁 Demo Dokümanları Ekle"):
        seed_demo_documents_to_disk(DOCUMENTS_DIR)
        st.sidebar.info("Demo dokümanlar diske yazıldı. 'Yeniden Dizinle' butonuna basınız.")

    # Chat & Document Tabs
    tab_chat, tab_docs = st.tabs(["💬 Soru & Cevap", "📚 Doküman Yönetimi"])

    with tab_chat:
        if "messages" not in st.session_state:
            st.session_state.messages = []

        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])
                if "citations" in message and message["citations"]:
                    with st.expander("📌 Kaynak Parçalar"):
                        for c in message["citations"]:
                            st.markdown(f"**{c['source_name']}** (Chunk {c['chunk_index']}) - Benzerlik: `{c['score']:.4f}`")
                            st.caption(c["chunk_text"])

        if prompt := st.chat_input("Dokümanlarınız hakkında bir soru sorun..."):
            st.session_state.messages.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.markdown(prompt)

            with st.chat_message("assistant"):
                with st.spinner("Yerel model yanıt üretiyor..."):
                    result = pipeline.answer_question(prompt, top_k=top_k, similarity_threshold=similarity_threshold)

                st.markdown(result["answer"])

                citations = []
                if result["used_chunks"]:
                    with st.expander("📌 Kullanılan Kaynaklar"):
                        for chunk in result["used_chunks"]:
                            citations.append(chunk)
                            st.markdown(f"• **{chunk['source_name']}** | Parça {chunk['chunk_index']} | Skor: `{chunk['score']:.4f}`")
                            st.info(chunk["chunk_text"])

                st.session_state.messages.append({"role": "assistant", "content": result["answer"], "citations": citations})

    with tab_docs:
        upload_types = list(supported_extensions_list())
        st.subheader(f"Doküman Ekleme ({', '.join('.' + t for t in upload_types)})")
        st.caption("PDF, Word, PowerPoint, CSV ve HTML dosyaları otomatik metne çevrilir.")
        uploaded_file = st.file_uploader("Dosya Seç", type=upload_types)
        if uploaded_file is not None:
            DOCUMENTS_DIR.mkdir(parents=True, exist_ok=True)
            save_path = DOCUMENTS_DIR / uploaded_file.name
            save_path.write_bytes(uploaded_file.getbuffer())
            st.success(f"'{uploaded_file.name}' kaydedildi. Sol menüden 'Yeniden Dizinle' butonuna basınız.")


if __name__ == "__main__":
    main()
