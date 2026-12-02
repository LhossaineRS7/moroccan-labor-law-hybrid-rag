import os
from time import perf_counter
from typing import Literal
from fastapi import HTTPException
from google.genai import types

from dotenv import load_dotenv
from fastapi import FastAPI, Response
from google import genai
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from pydantic import BaseModel, Field

from rag_helper import RAGBase

load_dotenv()
gemini_client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
rag_system = RAGBase(index=None, llm_client=gemini_client)

app = FastAPI(title="Moroccan Labor Code RAG")

# --- PROMETHEUS METRICS ---
REQUEST_COUNT = Counter(
    "rag_requests_total", "Total number of RAG questions asked"
)
NO_INFO_COUNT = Counter(
    "rag_no_info_total",
    "Questions where RAG returned Je n'ai pas l'information",
)
FEEDBACK_COUNT = Counter(
    "rag_feedback_total",
    "User feedback on RAG answers",
    ["vote"],  # "up" or "down"
)
LATENCY_HISTOGRAM = Histogram(
    "rag_stage_duration_seconds",
    "Time spent in each RAG stage",
    ["stage"],
)


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)


class FeedbackRequest(BaseModel):
    vote: Literal["up", "down"]


@app.post("/ask")
def ask(request: AskRequest):
    REQUEST_COUNT.inc()
    start = perf_counter()

    articles = rag_system.search(request.question, num_results=10, k_rrf=1)
    after_search = perf_counter()
    retrieval_sec = after_search - start
    LATENCY_HISTOGRAM.labels(stage="retrieval").observe(retrieval_sec)

    prompt = rag_system.build_prompt(request.question, articles)
    answer = rag_system.llm(prompt)
    end = perf_counter()
    llm_sec = end - after_search
    LATENCY_HISTOGRAM.labels(stage="llm").observe(llm_sec)

    if "Je n'ai pas l'information" in answer:
        NO_INFO_COUNT.inc()

    return {
        "answer": answer,
        "retrieved_articles": articles,
        "retrieval_ms": round(retrieval_sec * 1000, 1),
        "total_ms": round((end - start) * 1000, 1),
    }


@app.post("/feedback")
def feedback(request: FeedbackRequest):
    FEEDBACK_COUNT.labels(vote=request.vote).inc()
    return {"status": "recorded", "vote": request.vote}


@app.get("/metrics")
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

AGENT_INSTRUCTIONS = """
Vous êtes un assistant spécialisé dans le Code du Travail marocain.
Pour toute question juridique, utilisez l'outil de recherche avant de répondre.
Répondez uniquement à partir des articles retournés par l'outil.
Citez les numéros des articles utilisés.
Si les articles ne permettent pas de répondre, répondez exactement :
"Je n'ai pas l'information."
""".strip()

AGENT_SEARCH_TOOL = types.Tool(
    function_declarations=[
        types.FunctionDeclaration(
            name="search",
            description=(
                "Recherche les articles pertinents dans le Code du Travail marocain."
            ),
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "query": types.Schema(
                        type=types.Type.STRING,
                        description="La requête juridique à rechercher.",
                    )
                },
                required=["query"],
            ),
        )
    ]
)

AGENT_TOOL_CALLS = Counter(
    "rag_agent_tool_calls_total",
    "Number of Elasticsearch search calls made by the agent",
)

@app.post("/ask-agent")
def ask_agent(request: AskRequest):
    question = request.question.strip()
    if not question:
        raise HTTPException(status_code=422, detail="Question cannot be blank.")

    REQUEST_COUNT.inc()
    started = perf_counter()

    contents = [
        types.Content(
            role="user",
            parts=[types.Part.from_text(text=question)],
        )
    ]

    articles_by_number = {}
    retrieval_seconds = 0.0
    llm_seconds = 0.0
    tool_call_count = 0
    answer = None

    config = types.GenerateContentConfig(
        system_instruction=AGENT_INSTRUCTIONS,
        tools=[AGENT_SEARCH_TOOL],
        automatic_function_calling=types.AutomaticFunctionCallingConfig(
            disable=True
        ),
        temperature=0.1,
    )

    # Allow up to 4 tool calls, followed by a final answer.
    for turn in range(5):
        llm_started = perf_counter()

        response = gemini_client.models.generate_content(
            model=rag_system.model,  # Reuse the model already configured in RAGBase
            contents=contents,
            config=config,
        )

        llm_seconds += perf_counter() - llm_started

        if not response.candidates:
            raise HTTPException(
                status_code=502,
                detail="Gemini returned no response candidates.",
            )

        # Add the model turn, including any function call, to this request's history.
        contents.append(response.candidates[0].content)

        function_calls = response.function_calls or []

        # No tool call means Gemini has produced its final answer.
        if not function_calls:
            answer = response.text or "Je n'ai pas l'information."
            break

        if turn == 4 or tool_call_count + len(function_calls) > 4:
            raise HTTPException(
                status_code=502,
                detail="Agent exceeded the maximum number of search calls.",
            )

        for function_call in function_calls:
            if function_call.name != "search":
                raise HTTPException(
                    status_code=502,
                    detail=f"Unexpected tool requested: {function_call.name}",
                )

            args = function_call.args or {}
            query = str(args.get("query") or question)

            search_started = perf_counter()
            articles = rag_system.search(
                query,
                num_results=10,
                k_rrf=1,
            )
            retrieval_seconds += perf_counter() - search_started

            # Keep articles for the API response and Streamlit citations.
            tool_articles = []
            for article in articles:
                article_number = str(article.get("article_number", "N/A"))
                articles_by_number.setdefault(article_number, article)

                # Send the legal text and its article number back to Gemini.
                tool_articles.append(
                    {
                        "article_number": article_number,
                        "text": article.get("content", ""),
                    }
                )

            AGENT_TOOL_CALLS.inc()
            tool_call_count += 1

            tool_response = types.Part.from_function_response(
                name="search",
                response={"articles": tool_articles},
            )

            contents.append(
                types.Content(
                    role="user",
                    parts=[tool_response],
                )
            )

    if answer is None:
        raise HTTPException(
            status_code=502,
            detail="Agent did not produce a final answer.",
        )

    LATENCY_HISTOGRAM.labels(stage="retrieval").observe(retrieval_seconds)
    LATENCY_HISTOGRAM.labels(stage="llm").observe(llm_seconds)

    if "Je n'ai pas l'information" in answer:
        NO_INFO_COUNT.inc()

    return {
        "answer": answer,
        "retrieved_articles": list(articles_by_number.values()),
        "retrieval_ms": round(retrieval_seconds * 1000, 1),
        "total_ms": round((perf_counter() - started) * 1000, 1),
        "agent_tool_calls": tool_call_count,
    }