#!/usr/bin/env python3
"""Compare classic RAG and agentic RAG through the FastAPI endpoints.

Measures:
- Expected-article Hit@5, Hit@10, and MRR@10
- Agent tool-call count and four-call-budget compliance
- End-to-end request time and API-reported latency
- Saves answers for later review

"""

import argparse
import hashlib
import json
import random
import re
import statistics
import time
import unicodedata
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen


BASE_DIR = Path(__file__).resolve().parent


def normalize_article(value):
    if value is None:
        return ""

    value = unicodedata.normalize("NFKC", str(value)).strip()
    value = re.sub(
        r"^(?:article|art\.?)\s*",
        "",
        value,
        flags=re.IGNORECASE,
    )
    return re.sub(r"\s+", "", value).casefold()


def load_cases(dataset_path, limit, seed):
    with open(dataset_path, "r", encoding="utf-8") as file:
        data = json.load(file)

    if not isinstance(data, list) or not data:
        raise ValueError(f"{dataset_path} must contain a non-empty JSON list.")

    # Select one question per expected article, so one article does not
    # dominate the sample just because it has several generated questions.
    questions_by_article = {}

    for item in data:
        question = str(item.get("question", "")).strip()
        article = str(item.get("article_number", "")).strip()
        normalized_article = normalize_article(article)

        if question and normalized_article:
            questions_by_article.setdefault(normalized_article, []).append(
                {
                    "question": question,
                    "expected_article": article,
                }
            )

    rng = random.Random(seed)
    article_ids = sorted(questions_by_article)
    rng.shuffle(article_ids)

    cases = []

    for article_id in article_ids:
        item = rng.choice(questions_by_article[article_id])
        question_id = hashlib.sha256(
            (
                normalize_article(item["expected_article"])
                + "\n"
                + item["question"]
            ).encode("utf-8")
        ).hexdigest()[:16]

        cases.append({
            "question_id": question_id,
            "question": item["question"],
            "expected_article": item["expected_article"],
        })

        if limit > 0 and len(cases) >= limit:
            break

    if not cases:
        raise ValueError("No usable questions found in the dataset.")

    return cases


def call_api(base_url, endpoint, question, timeout):
    body = json.dumps({"question": question}).encode("utf-8")
    request = Request(
        f"{base_url.rstrip('/')}{endpoint}",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    started = time.perf_counter()

    try:
        with urlopen(request, timeout=timeout) as response:
            response_body = response.read().decode("utf-8")
            elapsed_ms = (time.perf_counter() - started) * 1000
            payload = json.loads(response_body)

            if not isinstance(payload, dict):
                raise ValueError("The API response is not a JSON object.")

            return payload, elapsed_ms, None

    except HTTPError as error:
        elapsed_ms = (time.perf_counter() - started) * 1000
        details = error.read().decode("utf-8", errors="replace")[:500]
        return None, elapsed_ms, f"HTTP {error.code}: {details}"

    except Exception as error:
        elapsed_ms = (time.perf_counter() - started) * 1000
        return None, elapsed_ms, str(error)


def get_article_ranking(payload):
    raw_articles = payload.get("retrieved_articles") or []
    ranking = []
    seen = set()

    if not isinstance(raw_articles, list):
        return ranking

    for item in raw_articles:
        if isinstance(item, dict):
            article = item.get("article_number")

            if article is None:
                source = item.get("_source") or {}
                article = source.get("article_number")
        else:
            article = item

        article = normalize_article(article)

        if article and article not in seen:
            ranking.append(article)
            seen.add(article)

    return ranking


def to_number(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def make_result(payload, wall_ms, expected_article):
    ranking = get_article_ranking(payload)
    expected = normalize_article(expected_article)

    rank = None
    if expected in ranking:
        rank = ranking.index(expected) + 1

    raw_tool_calls = to_number(payload.get("agent_tool_calls"))
    tool_calls = int(raw_tool_calls) if raw_tool_calls is not None else None

    return {
        "answer": str(payload.get("answer") or ""),
        "retrieved_articles": ranking,
        "expected_article_rank": rank,
        "hit_at_5": int(rank is not None and rank <= 5),
        "hit_at_10": int(rank is not None and rank <= 10),
        "mrr_at_10": 1.0 / rank if rank is not None and rank <= 10 else 0.0,
        "agent_tool_calls": tool_calls,
        "tool_trace": payload.get("tool_trace", []),
        "api_retrieval_ms": to_number(payload.get("retrieval_ms")),
        "api_total_ms": to_number(payload.get("total_ms")),
        "request_wall_ms": round(wall_ms, 2),
        "response_fields": sorted(payload.keys()),
    }


def mean(values):
    return sum(values) / len(values) if values else None


def percentile_95(values):
    if not values:
        return None

    values = sorted(values)
    index = max(0, int(0.95 * len(values) + 0.999) - 1)
    return values[index]


def summarize_route(cases, results, route, max_tool_calls):
    route_results = [
        results[case["question_id"]].get(route)
        for case in cases
    ]

    failures = [
        result for result in route_results
        if not result or result.get("error")
    ]
    successful = [
        result for result in route_results
        if result and not result.get("error")
    ]

    summary = {
        "requested": len(route_results),
        "successful": len(successful),
        "failed": len(failures),
        "hit_rate_at_5": mean([r["hit_at_5"] for r in successful]),
        "hit_rate_at_10": mean([r["hit_at_10"] for r in successful]),
        "mrr_at_10": mean([r["mrr_at_10"] for r in successful]),
        "median_request_wall_ms": (
            statistics.median(
                r["request_wall_ms"] for r in successful
            )
            if successful else None
        ),
        "p95_request_wall_ms": percentile_95(
            [r["request_wall_ms"] for r in successful]
        ),
    }

    if route == "agent":
        tool_counts = [
            r["agent_tool_calls"]
            for r in successful
            if r["agent_tool_calls"] is not None
        ]

        summary.update({
            "responses_with_tool_count": len(tool_counts),
            "mean_tool_calls": mean(tool_counts),
            "max_tool_calls_observed": max(tool_counts) if tool_counts else None,
            "zero_tool_call_responses": sum(
                calls == 0 for calls in tool_counts
            ),
            "tool_call_budget_violations": sum(
                calls > max_tool_calls for calls in tool_counts
            ),
        })

    return summary


def save_results(path, cases, results, metadata):
    document = {
        "evaluation": (
            "Exploratory comparison on synthetic development questions. "
            "This is not a legal-answer accuracy score."
        ),
        **metadata,
        "results": [
            results[case["question_id"]]
            for case in cases
            if case["question_id"] in results
        ],
    }

    temporary_path = path.with_name(path.name + ".tmp")
    with open(temporary_path, "w", encoding="utf-8") as file:
        json.dump(document, file, ensure_ascii=False, indent=2)
    temporary_path.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        choices=["agent", "both"],
        default="both",
        help="'both' compares /ask and /ask-agent; 'agent' tests only /ask-agent.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=3,
        help="Questions to run; use 3 for the first test, 20 for a larger run.",
    )
    parser.add_argument(
        "--base-url",
        default="http://localhost:8000",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=BASE_DIR / "ground_truth.json",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=BASE_DIR / "agent_eval_results.json",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=300,
    )
    parser.add_argument(
        "--pause",
        type=float,
        default=5.0,
        help="Pause between API requests, in seconds.",
    )
    parser.add_argument(
        "--max-tool-calls",
        type=int,
        default=4,
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="Ignore previous results and run the selected questions again.",
    )
    args = parser.parse_args()

    if args.limit < 0:
        parser.error("--limit must be 0 or greater; 0 means all articles.")

    cases = load_cases(args.dataset, args.limit, args.seed)

    routes = [("agent", "/ask-agent")]
    if args.mode == "both":
        routes = [
            ("classic", "/ask"),
            ("agent", "/ask-agent"),
        ]

    results = {}

    if args.output.exists() and not args.fresh:
        try:
            with open(args.output, "r", encoding="utf-8") as file:
                previous = json.load(file)

            for row in previous.get("results", []):
                if row.get("question_id"):
                    results[row["question_id"]] = row
        except (json.JSONDecodeError, OSError):
            print("Could not reuse the previous results file; starting fresh.")

    for case in cases:
        question_id = case["question_id"]

        row = results.get(question_id, {
            **case,
        })
        row.update(case)
        results[question_id] = row

        for route, endpoint in routes:
            previous_result = row.get(route)

            # Resume successful requests. Failed requests can be retried.
            if (
                not args.fresh
                and previous_result
                and not previous_result.get("error")
            ):
                print(f"Skipping completed {route} request: {question_id}")
                continue

            print(
                f"\n[{route}] {case['question']}"
                f"\nExpected article: {case['expected_article']}"
            )

            payload, wall_ms, error = call_api(
                base_url=args.base_url,
                endpoint=endpoint,
                question=case["question"],
                timeout=args.timeout,
            )

            if error:
                row[route] = {
                    "error": error,
                    "request_wall_ms": round(wall_ms, 2),
                }
                print(f"Request failed: {error}")
            else:
                row[route] = make_result(
                    payload=payload,
                    wall_ms=wall_ms,
                    expected_article=case["expected_article"],
                )
                print(
                    f"Target article rank: "
                    f"{row[route]['expected_article_rank']}"
                    f" | Request time: {wall_ms / 1000:.1f}s"
                )

                if route == "agent":
                    print(
                        f"Agent tool calls: "
                        f"{row[route]['agent_tool_calls']}"
                    )

            metadata = {
                "base_url": args.base_url,
                "mode": args.mode,
                "max_tool_calls_expected": args.max_tool_calls,
                "sample_size": len(cases),
                "selection": "one randomly selected question per article; fixed seed",
            }
            save_results(args.output, cases, results, metadata)

            if args.pause > 0:
                time.sleep(args.pause)

    print(f"\n=== SUMMARY: {len(cases)} QUESTIONS ===")

    summaries = {}

    for route, _ in routes:
        summary = summarize_route(
            cases=cases,
            results=results,
            route=route,
            max_tool_calls=args.max_tool_calls,
        )
        summaries[route] = summary

        print(f"\n{route.upper()}")
        print(f"Successful requests: {summary['successful']}/{summary['requested']}")

        if summary["successful"]:
            print(f"Hit@5:  {summary['hit_rate_at_5'] * 100:.1f}%")
            print(f"Hit@10: {summary['hit_rate_at_10'] * 100:.1f}%")
            print(f"MRR@10: {summary['mrr_at_10']:.3f}")
            print(
                "Median end-to-end request time: "
                f"{summary['median_request_wall_ms'] / 1000:.1f}s"
            )

        if route == "agent":
            print(f"Mean tool calls: {summary['mean_tool_calls']}")
            print(
                "Tool-call budget violations: "
                f"{summary['tool_call_budget_violations']}"
            )

    if args.mode == "both":
        paired = [
            results[case["question_id"]]
            for case in cases
            if (
                results[case["question_id"]].get("classic")
                and results[case["question_id"]].get("agent")
                and not results[case["question_id"]]["classic"].get("error")
                and not results[case["question_id"]]["agent"].get("error")
            )
        ]

        if paired:
            hit_delta = mean([
                row["agent"]["hit_at_5"] - row["classic"]["hit_at_5"]
                for row in paired
            ])
            print(
                "\nAgent minus classic Hit@5: "
                f"{hit_delta * 100:+.1f} percentage points "
                f"({len(paired)} paired questions)"
            )

    metadata = {
        "base_url": args.base_url,
        "mode": args.mode,
        "max_tool_calls_expected": args.max_tool_calls,
        "sample_size": len(cases),
        "selection": "one randomly selected question per article; fixed seed",
        "summary": summaries,
    }
    save_results(args.output, cases, results, metadata)

    print(f"\nDetailed answers and results saved to: {args.output}")


if __name__ == "__main__":
    main()