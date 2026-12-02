#!/usr/bin/env python3
"""
JurisMaroc IA evaluation script.

Modes:
  --mode retrieval   Evaluate BM25, vector, and hybrid retrieval.
  --mode judge       Generate answers and run an LLM-as-a-Judge review.
  --mode generate    Generate synthetic questions and save ground_truth.json.
  --mode all         Run retrieval evaluation and judge.

The retrieval benchmark uses synthetic questions. It is useful for evaluating
and tuning this prototype, but it is not a real-user or legal-accuracy score.
"""

import argparse
import hashlib
import json
import os
import random
import re
import statistics
import time
import unicodedata
from collections import defaultdict
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types
from tqdm.auto import tqdm

from rag_helper import RAGBase, documents


# ---------------------------------------------------------------------------
# Paths and default settings
# ---------------------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

GROUND_TRUTH_PATH = BASE_DIR / "ground_truth.json"
RETRIEVAL_RESULTS_PATH = BASE_DIR / "retrieval_eval_results.json"
JUDGE_SAMPLE_PATH = BASE_DIR / "judge_sample_v2.json"
JUDGE_RESULTS_PATH = BASE_DIR / "judge_results_v2.json"

DEFAULT_MODEL = "gemini-3.1-flash-lite"

# These match RAGBase.search() in your app.
BM25_FIELDS = ["text", "article_number^2"]
ES_TOP_N = 20
APP_NUM_RESULTS = 10
DEFAULT_APP_K_RRF = 1

# RRF values tested on the existing synthetic question set.
RRF_K_VALUES = [1, 5, 10, 20, 40, 60]


# Load this project's .env without overwriting environment variables
# already set in the shell.
load_dotenv(BASE_DIR / ".env", override=False)


# ---------------------------------------------------------------------------
# General helpers
# ---------------------------------------------------------------------------

def normalize_article_number(value):
    """Normalize labels such as 'Article 184' and '184' for comparison."""
    if value is None:
        return ""

    value = unicodedata.normalize("NFKC", str(value)).strip()
    value = re.sub(
        r"^(?:article|art\.?)\s*",
        "",
        value,
        flags=re.IGNORECASE,
    )
    value = re.sub(
        r"^n\s*[°ºo]\s*",
        "",
        value,
        flags=re.IGNORECASE,
    )
    value = re.sub(r"\s+", "", value)

    return value.casefold()


def save_json_atomic(path, data):
    """Write JSON to a temporary file first, so interrupted runs don't corrupt it."""
    path = Path(path)
    temporary_path = path.with_name(path.name + ".tmp")

    with open(temporary_path, "w", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=2)

    temporary_path.replace(path)


def parse_json_response(text):
    """Parse JSON returned by Gemini, including a response inside code fences."""
    if not text:
        raise ValueError("Gemini returned an empty response.")

    text = text.strip()

    text = re.sub(
        r"^```(?:json)?\s*",
        "",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(r"\s*```$", "", text)

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Try extracting the JSON array or object if Gemini added extra text.
    for opening, closing in [("[", "]"), ("{", "}")]:
        start = text.find(opening)
        end = text.rfind(closing)

        if start >= 0 and end > start:
            candidate = text[start:end + 1]
            try:
                return json.loads(candidate)
            except json.JSONDecodeError:
                continue

    raise ValueError(f"Could not parse Gemini response as JSON: {text[:300]}")


def build_article_text_map():
    """
    Combine document chunks by article number.

    Returns:
        {
            normalized_article_number: {
                "article_number": original_label,
                "text": combined_article_text
            }
        }
    """
    records = {}

    for document in documents:
        raw_article_number = document.get("article_number")
        normalized = normalize_article_number(raw_article_number)

        if not normalized:
            continue

        text = document.get("text") or document.get("content") or ""
        text = str(text).strip()

        if not text:
            continue

        if normalized not in records:
            records[normalized] = {
                "article_number": str(raw_article_number),
                "chunks": [],
            }

        if text not in records[normalized]["chunks"]:
            records[normalized]["chunks"].append(text)

    result = {}

    for normalized, record in records.items():
        result[normalized] = {
            "article_number": record["article_number"],
            "text": "\n\n".join(record["chunks"]),
        }

    return result


def load_ground_truth(path=GROUND_TRUTH_PATH):
    """Load and validate the saved synthetic question set."""
    if not Path(path).exists():
        raise FileNotFoundError(
            f"{path} was not found. Use --mode generate or --mode all first."
        )

    with open(path, "r", encoding="utf-8") as file:
        raw_data = json.load(file)

    if not isinstance(raw_data, list):
        raise ValueError("ground_truth.json must contain a JSON list.")

    clean_data = []
    seen = set()

    for row_number, item in enumerate(raw_data, start=1):
        if not isinstance(item, dict):
            raise ValueError(f"Ground-truth row {row_number} is not an object.")

        question = str(item.get("question", "")).strip()
        article_number = item.get("article_number")

        if not question or article_number is None:
            raise ValueError(
                f"Ground-truth row {row_number} needs 'question' "
                "and 'article_number'."
            )

        article_number = str(article_number).strip()
        deduplication_key = (
            question.casefold(),
            normalize_article_number(article_number),
        )

        if deduplication_key in seen:
            continue

        seen.add(deduplication_key)
        clean_data.append({
            "question": question,
            "article_number": article_number,
        })

    if not clean_data:
        raise ValueError("ground_truth.json contains no valid questions.")

    return clean_data


# ---------------------------------------------------------------------------
# Gemini client and rate limiter
# ---------------------------------------------------------------------------

class GeminiPacer:
    """Keep Gemini requests apart to reduce free-tier rate-limit errors."""

    def __init__(self, minimum_interval_seconds=5.0):
        self.minimum_interval_seconds = max(
            0.0,
            float(minimum_interval_seconds),
        )
        self.last_request_start = 0.0

    def wait(self):
        if self.last_request_start:
            elapsed = time.monotonic() - self.last_request_start
            remaining = self.minimum_interval_seconds - elapsed

            if remaining > 0:
                time.sleep(remaining)

        self.last_request_start = time.monotonic()


def create_gemini_client():
    api_key = os.environ.get("GEMINI_API_KEY")

    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY is missing. Add it to your local .env file "
            "or export it in your shell. Do not commit the key."
        )

    return genai.Client(api_key=api_key)


def generate_content_with_retry(
    client,
    model,
    contents,
    config,
    pacer,
    max_attempts=4,
):
    """Make a paced Gemini request with retries for transient API errors."""
    for attempt in range(1, max_attempts + 1):
        pacer.wait()

        try:
            return client.models.generate_content(
                model=model,
                contents=contents,
                config=config,
            )
        except Exception as error:
            if attempt == max_attempts:
                raise

            delay_seconds = min(5 * (2 ** (attempt - 1)), 60)
            print(
                f"Gemini request failed "
                f"(attempt {attempt}/{max_attempts}): {error}"
            )
            print(f"Retrying in {delay_seconds} seconds...")
            time.sleep(delay_seconds)


# ---------------------------------------------------------------------------
# Optional: generate the synthetic question set
# ---------------------------------------------------------------------------

QUESTION_GENERATION_PROMPT = """
Vous simulez un salarié ou un employeur marocain qui pose des questions
sur le Code du travail marocain.

À partir de l'article suivant, générez 3 questions réalistes et concrètes
auxquelles cet article répond.

RÈGLES :
1. Ne mentionnez pas le numéro de l'article dans les questions.
2. Formulez des questions naturelles, par exemple sur une situation,
   un droit, une obligation ou un délai.
3. Répondez uniquement avec un tableau JSON de trois chaînes de caractères.

ARTICLE {article_number} :
{text}
""".strip()


def generate_ground_truth(
    client,
    model,
    pacer,
    number_of_articles=25,
    force=False,
):
    """Generate and save synthetic questions from a random article sample."""
    if GROUND_TRUTH_PATH.exists() and not force:
        existing = load_ground_truth()
        print(
            f"Reusing {len(existing)} questions from "
            f"{GROUND_TRUTH_PATH.name}."
        )
        return existing

    article_map = build_article_text_map()

    valid_articles = [
        record
        for record in article_map.values()
        if len(record["text"]) > 100
    ]

    if not valid_articles:
        raise RuntimeError(
            "No articles with enough text were found in rag_helper.documents."
        )

    rng = random.Random(42)
    selected_articles = rng.sample(
        valid_articles,
        k=min(number_of_articles, len(valid_articles)),
    )

    generated_questions = []
    seen_questions = set()

    for article in tqdm(
        selected_articles,
        desc="Generating synthetic questions",
    ):
        prompt = QUESTION_GENERATION_PROMPT.format(
            article_number=article["article_number"],
            text=article["text"],
        )

        try:
            response = generate_content_with_retry(
                client=client,
                model=model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    temperature=0.4,
                ),
                pacer=pacer,
            )

            parsed = parse_json_response(response.text)

            if isinstance(parsed, dict):
                parsed = parsed.get("questions", [])

            if not isinstance(parsed, list):
                raise ValueError("Expected a JSON list of questions.")

            for question in parsed[:3]:
                if not isinstance(question, str):
                    continue

                question = question.strip()

                if not question:
                    continue

                key = question.casefold()

                if key in seen_questions:
                    continue

                seen_questions.add(key)
                generated_questions.append({
                    "question": question,
                    "article_number": article["article_number"],
                })

        except Exception as error:
            print(
                f"Skipping Article {article['article_number']}: {error}"
            )

    if not generated_questions:
        raise RuntimeError("No questions were generated successfully.")

    save_json_atomic(GROUND_TRUTH_PATH, generated_questions)

    print(
        f"Saved {len(generated_questions)} questions to "
        f"{GROUND_TRUTH_PATH.name}."
    )

    return generated_questions


# ---------------------------------------------------------------------------
# Retrieval benchmark
# ---------------------------------------------------------------------------

def ensure_elasticsearch_index(rag_system):
    try:
        exists = rag_system.es_client.indices.exists(
            index=rag_system.index_name
        )
    except Exception as error:
        raise RuntimeError(
            "Could not connect to Elasticsearch. Check that Docker Compose "
            "is running and Elasticsearch is available."
        ) from error

    if not bool(exists):
        raise RuntimeError(
            f"Elasticsearch index '{rag_system.index_name}' does not exist. "
            "Run your ingestion script first."
        )


def search_bm25_only(rag_system, query):
    response = rag_system.es_client.search(
        index=rag_system.index_name,
        query={
            "multi_match": {
                "query": query,
                "fields": BM25_FIELDS,
            }
        },
        size=ES_TOP_N,
        _source=["article_number", "text"],
    )

    return response["hits"]["hits"]


def search_vector_only(rag_system, query):
    query_vector = rag_system.embedding_model.encode(query).tolist()

    response = rag_system.es_client.search(
        index=rag_system.index_name,
        knn={
            "field": "text_vector",
            "query_vector": query_vector,
            "k": ES_TOP_N,
            "num_candidates": 100,
        },
        _source=["article_number", "text"],
    )

    return response["hits"]["hits"]


def rrf_fuse_hits(bm25_hits, vector_hits, k_rrf):
    """
    Fuse Elasticsearch documents by _id, matching RAGBase.search().

    BM25 and vector search use equal weights, as in the current app.
    """
    scores = {}
    documents_by_id = {}

    for hits in (bm25_hits, vector_hits):
        for rank, hit in enumerate(hits):
            document_id = hit["_id"]
            documents_by_id[document_id] = hit

            scores[document_id] = scores.get(document_id, 0.0) + (
                1.0 / (rank + 1 + k_rrf)
            )

    ranked_ids = sorted(
        scores,
        key=lambda document_id: scores[document_id],
        reverse=True,
    )

    return [documents_by_id[document_id] for document_id in ranked_ids]


def article_number_from_result(result):
    """Read article_number from either an Elasticsearch hit or RAG result."""
    article_number = result.get("article_number")

    if article_number is None:
        source = result.get("_source") or {}
        article_number = source.get("article_number")

    return normalize_article_number(article_number)


def ranked_unique_articles(results):
    """Convert ranked documents into a deduplicated article ranking."""
    ranking = []
    seen = set()

    for result in results:
        article_number = article_number_from_result(result)

        if article_number and article_number not in seen:
            ranking.append(article_number)
            seen.add(article_number)

    return ranking


def metrics_for_ranking(ranking, expected_article):
    metrics = {}

    for k in (5, 10):
        top_k = ranking[:k]

        if expected_article in top_k:
            metrics[f"hit@{k}"] = 1.0
            metrics[f"mrr@{k}"] = 1.0 / (top_k.index(expected_article) + 1)
        else:
            metrics[f"hit@{k}"] = 0.0
            metrics[f"mrr@{k}"] = 0.0

    return metrics


def evaluate_cached_method(cached_runs, method, k_rrf=None):
    per_question = []

    for run in cached_runs:
        if method == "BM25":
            raw_results = run["bm25_hits"]

        elif method == "Vector k-NN":
            raw_results = run["vector_hits"]

        elif method == "Hybrid RRF":
            raw_results = rrf_fuse_hits(
                run["bm25_hits"],
                run["vector_hits"],
                k_rrf=k_rrf,
            )

            # The application returns the top 10 fused documents.
            raw_results = raw_results[:APP_NUM_RESULTS]

        else:
            raise ValueError(f"Unknown evaluation method: {method}")

        ranking = ranked_unique_articles(raw_results)
        metrics = metrics_for_ranking(
            ranking,
            run["expected_article"],
        )

        per_question.append({
            "question": run["question"],
            "expected_article": run["expected_article"],
            "ranked_articles_top_10": ranking[:APP_NUM_RESULTS],
            **metrics,
        })

    count = len(per_question)

    summary = {
        "n_questions": count,
        "hit_rate_at_5": sum(row["hit@5"] for row in per_question) / count,
        "mrr_at_5": sum(row["mrr@5"] for row in per_question) / count,
        "hit_rate_at_10": sum(row["hit@10"] for row in per_question) / count,
        "mrr_at_10": sum(row["mrr@10"] for row in per_question) / count,
    }

    return summary, per_question


def run_retrieval_evaluation(
    rag_system,
    ground_truth,
    app_k_rrf=DEFAULT_APP_K_RRF,
):
    ensure_elasticsearch_index(rag_system)

    # Warm up Elasticsearch and the embedding model before timing measured runs.
    warmup_question = ground_truth[0]["question"]
    search_bm25_only(rag_system, warmup_question)
    search_vector_only(rag_system, warmup_question)

    cached_runs = []

    for item in tqdm(ground_truth, desc="Retrieving benchmark results"):
        question = item["question"]
        expected_article = normalize_article_number(item["article_number"])

        if not expected_article:
            raise ValueError(
                f"Missing expected article for question: {question}"
            )

        started = time.perf_counter()
        bm25_hits = search_bm25_only(rag_system, question)
        bm25_ms = (time.perf_counter() - started) * 1000

        started = time.perf_counter()
        vector_hits = search_vector_only(rag_system, question)
        vector_ms = (time.perf_counter() - started) * 1000

        cached_runs.append({
            "question": question,
            "expected_article": expected_article,
            "bm25_hits": bm25_hits,
            "vector_hits": vector_hits,
            "bm25_ms": bm25_ms,
            "vector_ms": vector_ms,
        })

    # Tune k_rrf on this question set. Treat this as a development result,
    # because the same questions are used to select the parameter.
    k_values = sorted(set(RRF_K_VALUES + [app_k_rrf]))
    tuning_results = []

    for k_rrf in k_values:
        summary, _ = evaluate_cached_method(
            cached_runs,
            method="Hybrid RRF",
            k_rrf=k_rrf,
        )

        tuning_results.append({
            "k_rrf": k_rrf,
            **summary,
        })

    best_result = max(
        tuning_results,
        key=lambda result: (
            result["hit_rate_at_5"],
            result["mrr_at_5"],
        ),
    )
    best_k_rrf = best_result["k_rrf"]

    method_specs = [
        ("BM25", "BM25", None),
        ("Vector k-NN", "Vector k-NN", None),
        ("Hybrid RRF k=60", "Hybrid RRF", 60),
        (
            f"Hybrid RRF k={app_k_rrf} (current app)",
            "Hybrid RRF",
            app_k_rrf,
        ),
        (
            f"Hybrid RRF k={best_k_rrf} (best on this set)",
            "Hybrid RRF",
            best_k_rrf,
        ),
    ]

    method_results = {}

    for label, method, k_rrf in method_specs:
        summary, per_question = evaluate_cached_method(
            cached_runs,
            method=method,
            k_rrf=k_rrf,
        )

        method_results[label] = {
            "summary": summary,
            "per_question": per_question,
        }

    print(f"\n=== RETRIEVAL RESULTS: {len(cached_runs)} QUESTIONS ===")
    print(
        f"{'Method':43} "
        f"{'Hit@5':>9} {'MRR@5':>8} "
        f"{'Hit@10':>9} {'MRR@10':>8}"
    )

    for label, result in method_results.items():
        metrics = result["summary"]

        print(
            f"{label:43} "
            f"{metrics['hit_rate_at_5'] * 100:8.1f}% "
            f"{metrics['mrr_at_5']:8.3f} "
            f"{metrics['hit_rate_at_10'] * 100:8.1f}% "
            f"{metrics['mrr_at_10']:8.3f}"
        )

    print("\n=== RRF TUNING ON THIS QUESTION SET ===")
    for result in tuning_results:
        print(
            f"k_rrf={result['k_rrf']:>2}: "
            f"Hit@5={result['hit_rate_at_5'] * 100:5.1f}% | "
            f"MRR@5={result['mrr_at_5']:.3f} | "
            f"Hit@10={result['hit_rate_at_10'] * 100:5.1f}% | "
            f"MRR@10={result['mrr_at_10']:.3f}"
        )

    bm25_medians = [run["bm25_ms"] for run in cached_runs]
    vector_medians = [run["vector_ms"] for run in cached_runs]
    combined_medians = [
        run["bm25_ms"] + run["vector_ms"]
        for run in cached_runs
    ]

    latency_summary = {
        "median_bm25_ms": statistics.median(bm25_medians),
        "median_vector_search_ms": statistics.median(vector_medians),
        "median_combined_retrieval_components_ms": statistics.median(
            combined_medians
        ),
    }

    print("\n=== MEDIAN RETRIEVAL COMPONENT TIMES ===")
    print(f"BM25: {latency_summary['median_bm25_ms']:.1f} ms")
    print(
        "Vector search (including query embedding): "
        f"{latency_summary['median_vector_search_ms']:.1f} ms"
    )
    print(
        "BM25 + vector components: "
        f"{latency_summary['median_combined_retrieval_components_ms']:.1f} ms"
    )

    per_question_output = []

    for index, run in enumerate(cached_runs):
        row = {
            "question": run["question"],
            "expected_article": run["expected_article"],
            "bm25_ms": round(run["bm25_ms"], 2),
            "vector_ms": round(run["vector_ms"], 2),
            "methods": {},
        }

        for label, result in method_results.items():
            row["methods"][label] = result["per_question"][index]

        per_question_output.append(row)

    output = {
        "evaluation_type": (
            "Synthetic-question retrieval evaluation"
        ),
        "n_questions": len(cached_runs),
        "top_k_metrics": [5, 10],
        "app_k_rrf": app_k_rrf,
        "best_k_rrf_on_this_question_set": best_k_rrf,
        "rrf_tuning_results": tuning_results,
        "summary": {
            label: result["summary"]
            for label, result in method_results.items()
        },
        "median_retrieval_component_latency_ms": latency_summary,
        "per_question": per_question_output,
    }

    save_json_atomic(RETRIEVAL_RESULTS_PATH, output)

    print(f"\nDetailed results saved to {RETRIEVAL_RESULTS_PATH.name}.")
    print(
        "The selected RRF value was tuned on this same synthetic set"
    )


# ---------------------------------------------------------------------------
# Optional: answer generation and LLM-as-a-Judge
# ---------------------------------------------------------------------------

def stable_question_id(item):
    value = (
        normalize_article_number(item["article_number"])
        + "\n"
        + item["question"].strip()
    )
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:16]


def make_judge_sample(ground_truth, article_map, sample_size=20):
    """Select at most one question per article, using a repeatable sample."""
    questions_by_article = defaultdict(list)

    for item in ground_truth:
        normalized_article = normalize_article_number(
            item["article_number"]
        )

        if normalized_article not in article_map:
            continue

        questions_by_article[normalized_article].append(item)

    available_articles = sorted(questions_by_article)

    if not available_articles:
        raise RuntimeError(
            "No ground-truth questions have matching source article text."
        )

    rng = random.Random(42)
    selected_articles = rng.sample(
        available_articles,
        k=min(sample_size, len(available_articles)),
    )

    sample = []

    for article in selected_articles:
        item = dict(rng.choice(questions_by_article[article]))
        item["question_id"] = stable_question_id(item)
        sample.append(item)

    save_json_atomic(JUDGE_SAMPLE_PATH, sample)
    return sample


JUDGE_PROMPT = """
Vous évaluez une réponse produite par un assistant RAG sur le Code du travail
marocain.

QUESTION :
{question}

TEXTE DE RÉFÉRENCE :
Article {article_number}
{reference_text}

RÉPONSE DU SYSTÈME :
{answer}

Comparez la réponse au texte de référence fourni. Ne considérez pas une réponse
comme correcte simplement parce qu'elle cite le bon numéro d'article. Vérifiez
si ses affirmations importantes sont soutenues par le texte.

Utilisez une seule note :
- "RELEVANT" : la réponse répond directement à la question et ses affirmations
  principales sont soutenues par le texte.
- "PARTLY_RELEVANT" : la réponse est partiellement correcte, mais incomplète
  ou imprécise.
- "NON_RELEVANT" : la réponse est incorrecte, hors sujet, ou dit ne pas avoir
  l'information alors que le texte de référence répond à la question.

Répondez uniquement au format JSON :
{{"relevance": "RELEVANT | PARTLY_RELEVANT | NON_RELEVANT",
  "explanation": "Justification courte"}}
""".strip()


def generate_rag_answer(
    client,
    rag_system,
    question,
    search_results,
    model,
    pacer,
):
    prompt = rag_system.build_prompt(question, search_results)

    response = generate_content_with_retry(
        client=client,
        model=model,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=rag_system.instructions,
            temperature=0.3,
        ),
        pacer=pacer,
    )

    answer = (response.text or "").strip()

    if not answer:
        raise ValueError("Gemini returned an empty RAG answer.")

    return answer


def run_llm_judge(
    client,
    rag_system,
    ground_truth,
    judge_count=20,
    app_k_rrf=DEFAULT_APP_K_RRF,
    model=DEFAULT_MODEL,
    pacer=None,
):
    if pacer is None:
        pacer = GeminiPacer()

    ensure_elasticsearch_index(rag_system)

    article_map = build_article_text_map()
    judge_sample = make_judge_sample(
        ground_truth=ground_truth,
        article_map=article_map,
        sample_size=judge_count,
    )

    if JUDGE_RESULTS_PATH.exists():
        with open(JUDGE_RESULTS_PATH, "r", encoding="utf-8") as file:
            judge_results = json.load(file)

        if not isinstance(judge_results, list):
            judge_results = []
    else:
        judge_results = []

    completed_ids = {
        result.get("question_id")
        for result in judge_results
        if result.get("question_id")
    }

    allowed_labels = {
        "RELEVANT",
        "PARTLY_RELEVANT",
        "NON_RELEVANT",
    }

    print(
        f"\nJudging {len(judge_sample)} sampled questions. "
        f"Already completed: {len(completed_ids)}."
    )

    for item in tqdm(judge_sample, desc="Generating and judging answers"):
        question_id = item["question_id"]

        if question_id in completed_ids:
            continue

        question = item["question"]
        article_label = str(item["article_number"])
        normalized_article = normalize_article_number(article_label)
        reference_text = article_map[normalized_article]["text"]

        try:
            started = time.perf_counter()
            search_results = rag_system.search(
                question,
                num_results=APP_NUM_RESULTS,
                k_rrf=app_k_rrf,
            )
            retrieval_ms = (time.perf_counter() - started) * 1000

            ranked_articles = ranked_unique_articles(search_results)

            if normalized_article in ranked_articles:
                expected_article_rank = (
                    ranked_articles.index(normalized_article) + 1
                )
            else:
                expected_article_rank = None

            started = time.perf_counter()
            answer = generate_rag_answer(
                client=client,
                rag_system=rag_system,
                question=question,
                search_results=search_results,
                model=model,
                pacer=pacer,
            )
            answer_ms = (time.perf_counter() - started) * 1000

            judge_input = JUDGE_PROMPT.format(
                question=question,
                article_number=article_label,
                reference_text=reference_text,
                answer=answer,
            )

            started = time.perf_counter()
            response = generate_content_with_retry(
                client=client,
                model=model,
                contents=judge_input,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    temperature=0.0,
                ),
                pacer=pacer,
            )
            judge_ms = (time.perf_counter() - started) * 1000

            verdict = parse_json_response(response.text)
            relevance = str(verdict.get("relevance", "")).strip().upper()

            if relevance not in allowed_labels:
                raise ValueError(
                    f"Unexpected judge label: {relevance!r}"
                )

            result = {
                "question_id": question_id,
                "question": question,
                "expected_article": article_label,
                "expected_article_rank_in_retrieval": expected_article_rank,
                "retrieved_articles": ranked_articles,
                "answer": answer,
                "relevance": relevance,
                "explanation": verdict.get("explanation", ""),
                "retrieval_ms": round(retrieval_ms, 2),
                "answer_generation_ms": round(answer_ms, 2),
                "judge_ms": round(judge_ms, 2),
            }

            judge_results.append(result)
            completed_ids.add(question_id)

            # Save after every successful question, so an interruption is recoverable.
            save_json_atomic(JUDGE_RESULTS_PATH, judge_results)

        except Exception as error:
            print(f"\nCould not finish {question_id}: {error}")

    counts = {
        "RELEVANT": 0,
        "PARTLY_RELEVANT": 0,
        "NON_RELEVANT": 0,
    }

    for result in judge_results:
        label = result.get("relevance")
        if label in counts:
            counts[label] += 1

    total = sum(counts.values())

    print(f"\n=== LLM-AS-A-JUDGE: {total} COMPLETED ANSWERS ===")

    if total:
        for label, count in counts.items():
            print(
                f"{label:18}: {count}/{total} "
                f"({count / total * 100:.1f}%)"
            )
    else:
        print("No answers were judged successfully.")

    print(f"Results saved to {JUDGE_RESULTS_PATH.name}.")
    print(
        "These are automatic judge labels, not verified legal-accuracy "
        "measurements."
    )


# ---------------------------------------------------------------------------
# Command-line entry point
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate the JurisMaroc RAG prototype."
    )

    parser.add_argument(
        "--mode",
        choices=["all", "retrieval", "judge", "generate"],
        default="all",
        help=(
            "all: retrieval plus LLM judge; retrieval: search only; "
            "judge: generate/judge answers; generate: create questions."
        ),
    )

    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=f"Gemini model name (default: {DEFAULT_MODEL}).",
    )

    parser.add_argument(
        "--num-articles",
        type=int,
        default=25,
        help="Articles sampled when generating questions.",
    )

    parser.add_argument(
        "--judge-count",
        type=int,
        default=20,
        help="Maximum number of questions sampled for the judge.",
    )

    parser.add_argument(
        "--app-k-rrf",
        type=int,
        default=DEFAULT_APP_K_RRF,
        help="k_rrf value currently used by the app.",
    )

    parser.add_argument(
        "--gemini-interval",
        type=float,
        default=5.0,
        help="Minimum seconds between Gemini requests.",
    )

    parser.add_argument(
        "--force-regenerate",
        action="store_true",
        help="Regenerate ground_truth.json even if it already exists.",
    )

    return parser.parse_args()


def main():
    args = parse_args()

    if args.force_regenerate and args.mode not in {"all", "generate"}:
        raise SystemExit(
            "--force-regenerate can only be used with --mode all "
            "or --mode generate."
        )

    # Generation-only mode: preserve the existing questions unless forced.
    if (
        args.mode == "generate"
        and GROUND_TRUTH_PATH.exists()
        and not args.force_regenerate
    ):
        existing = load_ground_truth()
        print(
            f"{GROUND_TRUTH_PATH.name} already exists with "
            f"{len(existing)} questions."
        )
        print("Use --force-regenerate if you really want to replace it.")
        return

    client = None
    pacer = GeminiPacer(args.gemini_interval)

    if args.mode in {"all", "judge", "generate"}:
        client = create_gemini_client()

    # Generate questions if explicitly requested or if --mode all has no
    # saved question file yet.
    if args.mode == "generate":
        generate_ground_truth(
            client=client,
            model=args.model,
            pacer=pacer,
            number_of_articles=args.num_articles,
            force=args.force_regenerate,
        )
        return

    if args.mode == "all" and (
        not GROUND_TRUTH_PATH.exists() or args.force_regenerate
    ):
        generate_ground_truth(
            client=client,
            model=args.model,
            pacer=pacer,
            number_of_articles=args.num_articles,
            force=args.force_regenerate,
        )

    ground_truth = load_ground_truth()

    print(f"Loaded {len(ground_truth)} questions.")

    rag_system = RAGBase(
        index=None,
        llm_client=client,
        model=args.model,
    )

    if args.mode in {"all", "retrieval"}:
        run_retrieval_evaluation(
            rag_system=rag_system,
            ground_truth=ground_truth,
            app_k_rrf=args.app_k_rrf,
        )

    if args.mode in {"all", "judge"}:
        run_llm_judge(
            client=client,
            rag_system=rag_system,
            ground_truth=ground_truth,
            judge_count=args.judge_count,
            app_k_rrf=args.app_k_rrf,
            model=args.model,
            pacer=pacer,
        )


if __name__ == "__main__":
    main()