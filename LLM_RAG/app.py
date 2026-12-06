import logging
import os
import time
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import Response
from google import genai
from google.genai import types
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    Counter,
    Histogram,
    generate_latest,
)
from pydantic import BaseModel

from rag_helper import RAGBase


# Load environment variables from .env
load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Gemini and RAG setup
# ---------------------------------------------------------------------------

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

if not GEMINI_API_KEY:
    raise RuntimeError(
        "GEMINI_API_KEY is missing. Add it to your local .env file."
    )

gemini_client = genai.Client(api_key=GEMINI_API_KEY)
rag_system = RAGBase(index=None, llm_client=gemini_client)


# ---------------------------------------------------------------------------
# Agent settings
# ---------------------------------------------------------------------------

SEARCH_RESULTS = 10
RRF_K = 1
MAX_AGENT_TOOL_CALLS = 4

# Allows up to four search calls and additional turns for a final answer.
MAX_AGENT_TURNS = MAX_AGENT_TOOL_CALLS + 2

AGENT_INSTRUCTIONS = """
Vous êtes un assistant spécialisé dans le Code du travail marocain (Loi 65-99).

Pour répondre à une question juridique, utilisez l'outil de recherche `search`.
Basez votre réponse uniquement sur les articles retournés par cet outil.
N'inventez pas de règles, d'articles ou d'informations juridiques.
Si les articles retournés ne permettent pas de répondre, dites :
"Je n'ai pas l'information."
Répondez en français de manière claire et concise.
""".strip()

SEARCH_TOOL = types.Tool(
    function_declarations=[
        types.FunctionDeclaration(
            name="search",
            description=(
                "Recherche les articles pertinents dans le Code du travail "
                "marocain à partir d'une question."
            ),
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "query": types.Schema(
                        type=types.Type.STRING,
                        description="La question ou requête à rechercher.",
                    )
                },
                required=["query"],
            ),
        )
    ]
)


# ---------------------------------------------------------------------------
# Prometheus metrics
# ---------------------------------------------------------------------------

REQUEST_COUNT = Counter(
    "rag_requests_total",
    "Number of RAG and agent requests.",
)

NO_INFO_COUNT = Counter(
    "rag_no_info_total",
    "Number of answers indicating that information was not found.",
)

FEEDBACK_COUNT = Counter(
    "rag_feedback_total",
    "User feedback submitted through the application.",
    ["vote"],
)

LATENCY_HISTOGRAM = Histogram(
    "rag_stage_duration_seconds",
    "Duration of RAG processing stages in seconds.",
    ["stage"],
)

AGENT_TOOL_CALLS = Counter(
    "rag_agent_tool_calls_total",
    "Number of search-tool calls made by the agent.",
)


# ---------------------------------------------------------------------------
# API models and helpers
# ---------------------------------------------------------------------------

class QuestionRequest(BaseModel):
    question: str


class FeedbackRequest(BaseModel):
    vote: str


def is_no_info_answer(answer: str) -> bool:
    normalized = answer.lower().replace("’", "'")
    return "je n'ai pas l'information" in normalized


def format_article(result: dict[str, Any]) -> dict[str, Any]:
    """Format a RAG result consistently for the API and Streamlit UI."""
    article_number = result.get("article_number") or "N/A"
    content = result.get("content") or result.get("text") or ""

    article = {
        "article_number": str(article_number),
        "content": str(content),
    }

    if result.get("rrf_score") is not None:
        article["rrf_score"] = result["rrf_score"]

    return article


def extract_response_parts(response: Any) -> tuple[Any, list[Any]]:
    """Return the first candidate's content and parts from a Gemini response."""
    candidates = getattr(response, "candidates", None) or []

    if not candidates:
        return None, []

    content = getattr(candidates[0], "content", None)
    parts = getattr(content, "parts", None) or []

    return content, list(parts)


def extract_response_text(response: Any, parts: list[Any]) -> str:
    """Get text from a Gemini response, including a safe fallback."""
    try:
        text = response.text
        if text and text.strip():
            return text.strip()
    except Exception:
        pass

    text_parts = [
        part.text.strip()
        for part in parts
        if getattr(part, "text", None) and part.text.strip()
    ]

    return "\n".join(text_parts).strip()


app = FastAPI(
    title="JurisMaroc IA API",
    description="API for classic and agentic RAG over the Moroccan Labour Code.",
    version="1.0.0",
)


# ---------------------------------------------------------------------------
# Classic RAG endpoint
# ---------------------------------------------------------------------------

@app.post("/ask")
def ask(request: QuestionRequest):
    REQUEST_COUNT.inc()

    question = request.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="La question est vide.")

    total_started = time.perf_counter()

    # Retrieve articles
    retrieval_started = time.perf_counter()
    try:
        search_results = rag_system.search(
            question,
            num_results=SEARCH_RESULTS,
            k_rrf=RRF_K,
        )
    except Exception as error:
        logger.exception("Elasticsearch retrieval failed for /ask.")
        raise HTTPException(
            status_code=503,
            detail="La recherche documentaire est indisponible.",
        ) from error

    retrieval_seconds = time.perf_counter() - retrieval_started
    LATENCY_HISTOGRAM.labels(stage="retrieval").observe(retrieval_seconds)

    # Generate answer
    prompt = rag_system.build_prompt(question, search_results)

    llm_started = time.perf_counter()
    try:
        answer = rag_system.llm(prompt) or ""
    except Exception as error:
        logger.exception("Gemini generation failed for /ask.")
        raise HTTPException(
            status_code=502,
            detail="La génération de réponse a échoué. Vérifiez Gemini et ses quotas.",
        ) from error

    llm_seconds = time.perf_counter() - llm_started
    LATENCY_HISTOGRAM.labels(stage="llm").observe(llm_seconds)

    if is_no_info_answer(answer):
        NO_INFO_COUNT.inc()

    total_ms = (time.perf_counter() - total_started) * 1000

    return {
        "answer": answer,
        "retrieved_articles": [
            format_article(result) for result in search_results
        ],
        "retrieval_ms": round(retrieval_seconds * 1000, 2),
        "llm_ms": round(llm_seconds * 1000, 2),
        "total_ms": round(total_ms, 2),
    }


# ---------------------------------------------------------------------------
# Agentic RAG endpoint
# ---------------------------------------------------------------------------

@app.post("/ask-agent")
def ask_agent(request: QuestionRequest):
    REQUEST_COUNT.inc()

    question = request.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="La question est vide.")

    total_started = time.perf_counter()

    contents = [
        types.Content(
            role="user",
            parts=[types.Part.from_text(text=question)],
        )
    ]

    tool_trace = []
    retrieved_by_key = {}

    actual_tool_calls = 0
    total_retrieval_ms = 0.0
    total_llm_ms = 0.0
    answer = ""

    generation_config = types.GenerateContentConfig(
        tools=[SEARCH_TOOL],
        automatic_function_calling=types.AutomaticFunctionCallingConfig(
            disable=True
        ),
        system_instruction=AGENT_INSTRUCTIONS,
        temperature=0.3,
    )

    for _ in range(MAX_AGENT_TURNS):
        # Ask Gemini for either a final answer or a tool call.
        llm_started = time.perf_counter()

        try:
            response = gemini_client.models.generate_content(
                model=rag_system.model,
                contents=contents,
                config=generation_config,
            )
        except Exception as error:
            logger.exception("Gemini generation failed for /ask-agent.")
            raise HTTPException(
                status_code=502,
                detail="L'appel à Gemini a échoué. Vérifiez le modèle et les quotas.",
            ) from error

        llm_seconds = time.perf_counter() - llm_started
        total_llm_ms += llm_seconds * 1000
        LATENCY_HISTOGRAM.labels(stage="llm").observe(llm_seconds)

        candidate_content, response_parts = extract_response_parts(response)

        function_calls = [
            part.function_call
            for part in response_parts
            if getattr(part, "function_call", None) is not None
        ]

        # No tool call means Gemini has returned its final response.
        if not function_calls:
            answer = extract_response_text(response, response_parts)
            break

        # Add Gemini's function-call message to the conversation history.
        if candidate_content is not None:
            contents.append(candidate_content)

        function_response_parts = []

        for function_call in function_calls:
            tool_name = str(getattr(function_call, "name", "") or "")

            if not tool_name:
                continue

            raw_args = getattr(function_call, "args", None) or {}

            if isinstance(raw_args, dict):
                args = raw_args
            else:
                try:
                    args = dict(raw_args)
                except (TypeError, ValueError):
                    args = {}

            query = str(args.get("query") or question).strip()

            if tool_name != "search":
                function_response_parts.append(
                    types.Part.from_function_response(
                        name=tool_name,
                        response={"error": "Outil non pris en charge."},
                    )
                )
                continue

            # Enforce the per-request search-call limit.
            if actual_tool_calls >= MAX_AGENT_TOOL_CALLS:
                tool_trace.append({
                    "step": len(tool_trace) + 1,
                    "query": query,
                    "articles_returned": [],
                    "search_ms": 0.0,
                    "executed": False,
                    "status": "blocked_tool_call_limit",
                })

                function_response_parts.append(
                    types.Part.from_function_response(
                        name=tool_name,
                        response={
                            "error": (
                                "Limite d'appels de recherche atteinte. "
                                "Répondez avec les résultats déjà disponibles."
                            )
                        },
                    )
                )
                continue

            # Execute one hybrid search and record its trajectory.
            search_started = time.perf_counter()

            try:
                search_results = rag_system.search(
                    query,
                    num_results=SEARCH_RESULTS,
                    k_rrf=RRF_K,
                )
            except Exception as error:
                logger.exception("Elasticsearch retrieval failed for agent.")
                raise HTTPException(
                    status_code=503,
                    detail="La recherche documentaire est indisponible.",
                ) from error

            search_seconds = time.perf_counter() - search_started
            search_ms = search_seconds * 1000

            total_retrieval_ms += search_ms
            LATENCY_HISTOGRAM.labels(stage="retrieval").observe(search_seconds)

            actual_tool_calls += 1
            AGENT_TOOL_CALLS.inc()

            formatted_results = [
                format_article(result) for result in search_results
            ]

            articles_returned = []
            for article in formatted_results:
                number = article["article_number"]
                if number not in articles_returned:
                    articles_returned.append(number)

                key = (article["article_number"], article["content"])
                retrieved_by_key.setdefault(key, article)

            # This is the trace returned by /ask-agent.
            tool_trace.append({
                "step": len(tool_trace) + 1,
                "query": query,
                "articles_returned": articles_returned,
                "search_ms": round(search_ms, 2),
                "executed": True,
                "status": "ok",
            })

            # Send the retrieved article text back to Gemini as tool output.
            tool_articles = [
                {
                    "article_number": article["article_number"],
                    "text": article["content"],
                }
                for article in formatted_results
            ]

            function_response_parts.append(
                types.Part.from_function_response(
                    name=tool_name,
                    response={
                        "query": query,
                        "articles": tool_articles,
                    },
                )
            )

        if not function_response_parts:
            break

        # Tool responses are sent back as a user message.
        contents.append(
            types.Content(
                role="user",
                parts=function_response_parts,
            )
        )

    if not answer:
        answer = (
            "Je n'ai pas pu finaliser la réponse avec les recherches effectuées. "
            "Veuillez reformuler votre question."
        )

    if is_no_info_answer(answer):
        NO_INFO_COUNT.inc()

    total_ms = (time.perf_counter() - total_started) * 1000

    return {
        "answer": answer,
        "retrieved_articles": list(retrieved_by_key.values()),
        "retrieval_ms": round(total_retrieval_ms, 2),
        "llm_ms": round(total_llm_ms, 2),
        "total_ms": round(total_ms, 2),
        "agent_tool_calls": actual_tool_calls,
        "tool_trace": tool_trace,
    }


# ---------------------------------------------------------------------------
# User feedback endpoint
# ---------------------------------------------------------------------------

@app.post("/feedback")
def feedback(request: FeedbackRequest):
    raw_vote = request.vote.strip()
    normalized_vote = raw_vote.lower()

    vote_mapping = {
        "up": "up",
        "👍": "up",
        "positive": "up",
        "down": "down",
        "👎": "down",
        "negative": "down",
    }

    vote = vote_mapping.get(normalized_vote)

    if vote is None:
        raise HTTPException(
            status_code=422,
            detail="Le vote doit être 'up'/'down' ou 👍/👎.",
        )

    FEEDBACK_COUNT.labels(vote=vote).inc()

    return {
        "status": "success",
        "vote": vote,
    }


# ---------------------------------------------------------------------------
# Prometheus metrics endpoint
# ---------------------------------------------------------------------------

@app.get("/metrics")
def metrics():
    return Response(
        content=generate_latest(),
        media_type=CONTENT_TYPE_LATEST,
    )