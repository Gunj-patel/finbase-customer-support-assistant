
import json
import sys
from pathlib import Path
from statistics import mean

BACKEND_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND_DIR))

from app.services.retriever import retrieve_relevant_chunks

QUESTIONS_FILE = BACKEND_DIR / "evaluation" / "test_questions.json"
VECTOR_STORE_DIR = BACKEND_DIR / "vector_store"
OUTPUT_FILE = BACKEND_DIR / "evaluation" / "evaluation_results_v2.json"

TOP_K = 4


def normalize_sources(expected_source):
    if expected_source is None:
        return []

    if isinstance(expected_source, str):
        return [expected_source]

    if isinstance(expected_source, list):
        return expected_source

    raise ValueError(f"Invalid expected_source: {expected_source}")


def normalize_pages(expected_pages):
    if expected_pages is None:
        return []

    if not isinstance(expected_pages, list):
        raise ValueError(f"Invalid expected_pages: {expected_pages}")

    return [int(page) for page in expected_pages]


def calculate_metrics(retrieved_chunks, expected_sources):
    retrieved_sources = [
        Path(chunk["metadata"]["source"]).name
        for chunk in retrieved_chunks[:TOP_K]
    ]

    relevant_count = sum(
        source in expected_sources
        for source in retrieved_sources
    )

    # Precision among the chunks actually retrieved.
    precision = (
        relevant_count / len(retrieved_sources)
        if retrieved_sources else 0.0
    )

    relevant_documents = (
        set(retrieved_sources) & set(expected_sources)
    )

    recall = (
        len(relevant_documents) / len(expected_sources)
        if expected_sources else 0.0
    )

    reciprocal_rank = 0.0

    for rank, source in enumerate(retrieved_sources, start=1):
        if source in expected_sources:
            reciprocal_rank = 1 / rank
            break

    return {
        "precision_at_4": round(precision, 4),
        "recall_at_4": round(recall, 4),
        "reciprocal_rank": round(reciprocal_rank, 4),
        "retrieved_sources": retrieved_sources
    }


def calculate_page_metrics(
    retrieved_chunks,
    expected_sources,
    expected_pages
):
    """
    Calculate page-level metrics for questions with verified
    expected page numbers.
    """

    if not expected_pages or len(expected_sources) != 1:
        return None

    expected_source = expected_sources[0]

    retrieved_pages = []

    for chunk in retrieved_chunks[:TOP_K]:
        metadata = chunk["metadata"]

        retrieved_pages.append({
            "document": Path(metadata["source"]).name,
            "page": int(metadata["page"])
        })

    relevant_count = sum(
        item["document"] == expected_source
        and item["page"] in expected_pages
        for item in retrieved_pages
    )

    # Precision among the pages actually retrieved.
    precision = (
        relevant_count / len(retrieved_pages)
        if retrieved_pages else 0.0
    )

    retrieved_expected_pages = {
        item["page"]
        for item in retrieved_pages
        if (
            item["document"] == expected_source
            and item["page"] in expected_pages
        )
    }

    recall = (
        len(retrieved_expected_pages) / len(expected_pages)
    )

    reciprocal_rank = 0.0

    for rank, item in enumerate(retrieved_pages, start=1):
        if (
            item["document"] == expected_source
            and item["page"] in expected_pages
        ):
            reciprocal_rank = 1 / rank
            break

    return {
        "page_precision_at_4": round(precision, 4),
        "page_recall_at_4": round(recall, 4),
        "page_reciprocal_rank": round(reciprocal_rank, 4),
        "expected_pages": expected_pages,
        "retrieved_pages": retrieved_pages
    }


def main():
    if not QUESTIONS_FILE.exists():
        raise FileNotFoundError(
            f"Questions file not found: {QUESTIONS_FILE}"
        )

    if not VECTOR_STORE_DIR.exists():
        raise FileNotFoundError(
            f"Vector store not found: {VECTOR_STORE_DIR}"
        )

    with open(QUESTIONS_FILE, "r", encoding="utf-8") as file:
        test_data = json.load(file)

    questions = (
        test_data if isinstance(test_data, list)
        else test_data.get("questions", [])
    )

    if not questions:
        raise ValueError(
            "No questions found in test_questions.json."
        )

    answerable_metrics = []
    page_metrics = []
    question_results = []

    answerable_best_scores = []
    unsupported_best_scores = []

    unsupported_results = []

    print("\n========== FINBASE RETRIEVAL EVALUATION ==========\n")

    for index, item in enumerate(questions, start=1):
        question = item["question"]
        question_id = item.get("id", index)
        is_answerable = item.get("answerable", True)

        expected_sources = normalize_sources(
            item.get("expected_source")
        )

        expected_pages = normalize_pages(
            item.get("expected_pages")
        )

        print(f"[{index}/{len(questions)}] Question ID: {question_id}")
        print(f"Question: {question}")

        chunks = retrieve_relevant_chunks(
            question=question,
            persist_directory=str(VECTOR_STORE_DIR),
            top_k=TOP_K
        )

        retrieved_details = []
        rerank_scores = []

        for rank, chunk in enumerate(chunks, start=1):
            metadata = chunk["metadata"]
            distance = chunk.get("distance")
            rerank_score = chunk.get("rerank_score")

            if rerank_score is not None:
                rerank_score = float(rerank_score)
                rerank_scores.append(rerank_score)

            retrieved_details.append({
                "rank": rank,
                "document": Path(metadata["source"]).name,
                "page": int(metadata["page"]),
                "distance": (
                    float(distance) if distance is not None else None
                ),
                "retrieval_score": float(chunk["retrieval_score"]),
                "bm25_score": (
                    float(chunk["bm25_score"])
                    if chunk.get("bm25_score") is not None else None
                ),
                "rerank_score": rerank_score
            })

        best_score = max(rerank_scores) if rerank_scores else None

        result = {
            "question_id": question_id,
            "question": question,
            "answerable": is_answerable,
            "expected_sources": expected_sources,
            "expected_pages": expected_pages,
            "best_rerank_score": best_score,
            "retrieved_chunks": retrieved_details
        }

        if is_answerable:
            if not expected_sources:
                raise ValueError(
                    f"Question {question_id} has no expected_source."
                )

            metrics = calculate_metrics(
                chunks,
                expected_sources
            )

            result["metrics"] = metrics
            answerable_metrics.append(metrics)

            if best_score is not None:
                answerable_best_scores.append(best_score)

            print(f"Document Precision@4: {metrics['precision_at_4']}")
            print(f"Document Recall@4: {metrics['recall_at_4']}")
            print(f"Document MRR: {metrics['reciprocal_rank']}")
            print(f"Best Cross-Encoder Score: {best_score}")

            page_result = calculate_page_metrics(
                chunks,
                expected_sources,
                expected_pages
            )

            if page_result is not None:
                result["page_metrics"] = page_result
                page_metrics.append(page_result)

                print(
                    "Page Precision@4: "
                    f"{page_result['page_precision_at_4']}"
                )
                print(
                    "Page Recall@4: "
                    f"{page_result['page_recall_at_4']}"
                )
                print(
                    "Page MRR: "
                    f"{page_result['page_reciprocal_rank']}"
                )

        else:
            result["retrieval_candidates_found"] = bool(chunks)

            if best_score is not None:
                unsupported_best_scores.append(best_score)

            unsupported_results.append(result)

            print(
                "Unsupported question; candidates found: "
                f"{bool(chunks)}"
            )
            print(f"Best Cross-Encoder Score: {best_score}")

        question_results.append(result)
        print("-" * 55)

    if not answerable_metrics:
        raise ValueError("No answerable questions available.")

    score_analysis = {
        "answerable_questions_with_scores": len(answerable_best_scores),
        "unsupported_questions_with_scores": len(unsupported_best_scores),

        "answerable_best_score_min": (
            round(min(answerable_best_scores), 4)
            if answerable_best_scores else None
        ),
        "answerable_best_score_max": (
            round(max(answerable_best_scores), 4)
            if answerable_best_scores else None
        ),
        "answerable_best_score_mean": (
            round(mean(answerable_best_scores), 4)
            if answerable_best_scores else None
        ),

        "unsupported_best_score_min": (
            round(min(unsupported_best_scores), 4)
            if unsupported_best_scores else None
        ),
        "unsupported_best_score_max": (
            round(max(unsupported_best_scores), 4)
            if unsupported_best_scores else None
        ),
        "unsupported_best_score_mean": (
            round(mean(unsupported_best_scores), 4)
            if unsupported_best_scores else None
        )
    }

    summary = {
        "total_questions": len(questions),
        "answerable_questions": len(answerable_metrics),
        "unsupported_questions": len(unsupported_results),

        "document_precision_at_4": round(
            mean(m["precision_at_4"] for m in answerable_metrics),
            4
        ),
        "document_recall_at_4": round(
            mean(m["recall_at_4"] for m in answerable_metrics),
            4
        ),
        "document_mean_reciprocal_rank": round(
            mean(m["reciprocal_rank"] for m in answerable_metrics),
            4
        ),

        "page_evaluated_questions": len(page_metrics),

        "page_precision_at_4": (
            round(
                mean(m["page_precision_at_4"] for m in page_metrics),
                4
            )
            if page_metrics else None
        ),
        "page_recall_at_4": (
            round(
                mean(m["page_recall_at_4"] for m in page_metrics),
                4
            )
            if page_metrics else None
        ),
        "page_mean_reciprocal_rank": (
            round(
                mean(m["page_reciprocal_rank"] for m in page_metrics),
                4
            )
            if page_metrics else None
        ),

        "unsupported_questions_with_candidates": sum(
            item["retrieval_candidates_found"]
            for item in unsupported_results
        ),

        "cross_encoder_score_analysis": score_analysis,

        "evaluation_type": (
            "Document-level, annotated page-level, "
            "and Cross-Encoder score evaluation"
        ),
        "top_k": TOP_K
    }

    output = {
        "summary": summary,
        "question_results": question_results
    }

    with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
        json.dump(
            output,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("\n========== CROSS-ENCODER SCORE ANALYSIS ==========\n")

    for key, value in score_analysis.items():
        print(f"{key}: {value}")

    print("\n========== FINAL RESULTS ==========\n")

    for key, value in summary.items():
        print(f"{key}: {value}")

    print(f"\nResults saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
