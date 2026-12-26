"""Evaluate the RAG pipeline on 10 questions with a Before vs After comparison.

Compares:
- Baseline (Before): TOP_K=3 cosine-only retrieval, no summary sampling,
  unfiltered source list.
- Improved (After): TOP_K=4, summary-query evenly-spaced sampling,
  extract_cited_sources() filtering (empty on insufficient info).

Writes a compact Markdown report to results/evaluation_results.md.
"""

from pathlib import Path
import sys

SRC_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC_DIR))

from document_processor import RESULTS_DIR, create_chunks, load_documents
from rag_pipeline import (
    INSUFFICIENT_INFO,
    MIN_SIMILARITY,
    build_context_and_sources,
    extract_cited_sources,
    generate_answer,
    get_groq_client,
    get_groq_model,
    load_embedding_model,
    retrieve_evidence,
)
from vector_store import _create_faiss_index, search_chunks


EVAL_QUESTIONS = [
    ("Single-section", "What are the standard working hours and lunch break?"),
    ("Single-section", "How many paid casual and sick leave days do employees get?"),
    ("Single-section", "What is the COCOMO model and its three classifications?"),
    ("Single-section", "How do Gantt charts differ from PERT charts?"),
    (
        "Multi-section",
        "If an employee wants remote work and paid leave, what rules and approval steps apply?",
    ),
    (
        "Multi-section",
        "What are the four elements of the management spectrum and what is the purpose of software project planning?",
    ),
    ("Summary", "Tell me about this document and summarize its key points."),
    (
        "Unavailable",
        "What is the company's salary structure and annual bonus percentage?",
    ),
    (
        "Unavailable",
        "Explain compiler design phases like lexical analysis and parsing.",
    ),
    ("Unavailable", "What is the maternity leave policy?"),
]


def _baseline_retrieve(question, index, metadata, model):
    """Before: TOP_K=3 cosine retrieval only (no summary sampling)."""
    results = search_chunks(question, index, metadata, model, top_k=3)
    if not results or results[0]["similarity_score"] < MIN_SIMILARITY:
        return []
    return [r for r in results if r["similarity_score"] >= MIN_SIMILARITY]


def _short_answer(text: str, limit: int = 160) -> str:
    clean = " ".join(text.split()).replace("|", "\\|")
    if len(clean) <= limit:
        return clean
    return clean[: limit - 3] + "..."


def _is_refusal(answer: str) -> bool:
    return INSUFFICIENT_INFO.lower() in answer.lower()


def main():
    print("Loading documents and building evaluation index...")
    docs = load_documents()
    chunks = create_chunks(docs)
    model = load_embedding_model()
    index, _ = _create_faiss_index(chunks, model, show_progress_bar=False)
    client = get_groq_client()
    active_model = get_groq_model()

    print(
        f"Indexed {len(chunks)} chunks across "
        f"{len({d['source'] for d in docs})} files. Model: {active_model}"
    )

    rows = []
    before_pass = 0
    after_pass = 0

    for idx, (category, question) in enumerate(EVAL_QUESTIONS, start=1):
        # --- BEFORE (Baseline) ---
        b_evidence = _baseline_retrieve(question, index, chunks, model)
        _, b_all_sources = build_context_and_sources(b_evidence)
        b_result = generate_answer(question, b_evidence, client, model_name=active_model)
        b_ans = b_result["answer"]
        b_src_count = len(b_all_sources)  # Unfiltered baseline sources
        b_refused = _is_refusal(b_ans)

        # --- AFTER (Improved) ---
        a_evidence = retrieve_evidence(question, index, chunks, model)
        a_result = generate_answer(question, a_evidence, client, model_name=active_model)
        a_ans = a_result["answer"]
        a_src_count = len(a_result["sources"])  # Filtered cited sources only
        a_refused = _is_refusal(a_ans)

        # Score correctness by category:
        # - Unavailable must refuse with 0 shown sources (after) / refuse (before)
        # - Answered categories must NOT refuse and must cite sources
        if category == "Unavailable":
            b_ok = b_refused and b_src_count == 0
            a_ok = a_refused and a_src_count == 0
        else:
            b_ok = (not b_refused) and b_src_count > 0
            a_ok = (not a_refused) and a_src_count > 0

        before_pass += int(b_ok)
        after_pass += int(a_ok)

        rows.append({
            "num": idx,
            "category": category,
            "question": question,
            "b_ok": "PASS" if b_ok else "FAIL",
            "b_src": b_src_count,
            "b_ans": _short_answer(b_ans),
            "a_ok": "PASS" if a_ok else "FAIL",
            "a_src": a_src_count,
            "a_ans": _short_answer(a_ans),
            "a_tokens": a_result["usage"].get("total_tokens", 0),
        })
        print(
            f"[{idx}/10] {category} | Before: {'PASS' if b_ok else 'FAIL'} "
            f"(src={b_src_count}) | After: {'PASS' if a_ok else 'FAIL'} (src={a_src_count})"
        )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    report_path = RESULTS_DIR / "evaluation_results.md"

    lines = [
        "# RAG Evaluation Results (Before vs After)",
        "",
        f"- **Model:** `{active_model}`",
        f"- **Documents:** {', '.join(sorted({d['source'] for d in docs}))}",
        f"- **Chunks indexed:** {len(chunks)}",
        f"- **Before (Baseline) score:** {before_pass}/{len(EVAL_QUESTIONS)}",
        f"- **After (Improved) score:** {after_pass}/{len(EVAL_QUESTIONS)}",
        "",
        "| # | Category | Question | Before | Src (B) | After | Src (A) | After Answer Preview |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in rows:
        lines.append(
            f"| {r['num']} | {r['category']} | {r['question']} | "
            f"{r['b_ok']} | {r['b_src']} | {r['a_ok']} | {r['a_src']} | {r['a_ans']} |"
        )

    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nSaved report: {report_path}")
    print(f"Summary — Before: {before_pass}/10 | After: {after_pass}/10")


if __name__ == "__main__":
    main()
