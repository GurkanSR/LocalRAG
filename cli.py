"""
Interactive Command Line Interface with Automated Self-Test.
"""

import argparse
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from config import DOCUMENTS_DIR, NOT_FOUND_RESPONSE
from database import DatabaseManager
from ingestion import seed_demo_documents_to_disk, get_all_documents
from rag_pipeline import LocalRAGPipeline


def print_banner() -> None:
    print("=" * 65)
    print(" In-Process Yerel RAG AI Asistanı (CLI)")
    print("=" * 65)


def print_result(result: dict) -> None:
    print(f"\nYanıt:\n{result['answer']}\n")
    if result["used_chunks"]:
        print("Referans Alınan Kaynaklar:")
        for chunk in result["used_chunks"]:
            print(f" • {chunk['source_name']} | Chunk {chunk['chunk_index']} | Benzerlik: {chunk['score']:.4f}")


def run_test_suite(pipeline: LocalRAGPipeline) -> None:
    test_cases = [
        ("RAG nedir ve halüsinasyonu nasıl engeller?", True),
        ("In-process yerel model mimarisinin avantajı nedir?", True),
        ("Kuantum yerçekimi teorisinin günlük hayattaki kullanım alanları nelerdir?", False),
    ]

    passed = 0
    print("\n--- TEST SÜRECİ BAŞLATILIYOR ---")
    for idx, (question, expect_found) in enumerate(test_cases, start=1):
        print(f"\n[Test {idx}] Soru: {question}")
        result = pipeline.answer_question(question)
        print(f"Sonuç: {result['answer']}")

        if not expect_found and result["answer"] == NOT_FOUND_RESPONSE:
            print("✓ BAŞARILI (Guardrail devrede)")
            passed += 1
        elif expect_found and result["answer"] != NOT_FOUND_RESPONSE:
            print("✓ BAŞARILI (Cevap üretildi)")
            passed += 1
        else:
            print("✗ UYARI: Sonuç beklenenden farklı.")

    print(f"\n--- TEST RAPORU: {passed}/{len(test_cases)} Başarılı ---")


def run_interactive_loop(pipeline: LocalRAGPipeline) -> None:
    print("\nSoru-Cevap Modu Aktif. Çıkmak için 'q', 'exit' yazın.\n")
    while True:
        try:
            user_input = input("Soru Sorun > ").strip()
        except (KeyboardInterrupt, EOFError):
            break

        if not user_input or user_input.lower() in {"q", "exit", "quit"}:
            break

        result = pipeline.answer_question(user_input)
        print_result(result)
        print("-" * 60)


def main() -> None:
    parser = argparse.ArgumentParser(description="In-Process Local RAG CLI")
    parser.add_argument("--query", type=str, help="Tek soru çalıştırır.")
    parser.add_argument("--test", action="store_true", help="Otomatik test paketini yürütür.")
    parser.add_argument("--rebuild", action="store_true", help="Veritabanını sıfırlayıp yeniden dizinler.")
    parser.add_argument("--seed-docs", action="store_true", help="Demo dokümanları diske yazar.")
    parser.add_argument("--docs-dir", type=Path, default=DOCUMENTS_DIR, help="Doküman dizini.")

    args = parser.parse_args()
    print_banner()

    if args.seed_docs:
        seed_demo_documents_to_disk(args.docs_dir)

    db_mgr = DatabaseManager()
    pipeline = LocalRAGPipeline(db_manager=db_mgr)

    try:
        if args.rebuild or db_mgr.get_stats()["chunks"] == 0:
            print("Bilgi tabanı dizinleniyor...")
            docs = get_all_documents(args.docs_dir)
            stats = pipeline.build_or_rebuild_index(docs, reset=True)
            print(f"Tamamlandı: {stats['documents']} doküman, {stats['chunks']} chunk.")

        if args.test:
            run_test_suite(pipeline)
        elif args.query:
            result = pipeline.answer_question(args.query)
            print_result(result)
        else:
            run_interactive_loop(pipeline)
    finally:
        pipeline.unload_models()


if __name__ == "__main__":
    main()
