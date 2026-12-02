# ⚖️ JurisMaroc IA — Assistant RAG Hybride & Agentique sur le Code du Travail Marocain

💬 Assistant documentaire juridique indépendant, spécialisé dans le **Code du Travail marocain (Loi n° 65-99)**.

 combinant :
- recherche hybride **BM25 + recherche vectorielle (k-NN)** avec fusion **RRF** dans **Elasticsearch**,
- génération de réponses avec **Gemini**,
- un mode **agentique** où le modèle peut relancer la recherche via un outil de tool-calling,
- une API **FastAPI** et une interface **Streamlit**,
- de l'observabilité temps réel via **Prometheus & Grafana**,
- une évaluation quantitative et un LLM-as-a-Judge.

---

## ✨ Fonctionnalités

- **Extraction & découpage juridique** : parsing automatique du Code du travail
  (Loi 65-99), découpage par article pour préserver le contexte légal.
- **Recherche hybride** : BM25 sur le texte et les numéros d'articles (`article_number^2`),
  k-NN sur des embeddings denses (`paraphrase-multilingual-MiniLM-L12-v2`, 384 dimensions),
  fusion **Reciprocal Rank Fusion** personnalisée.
- **Mode RAG classique** (`POST /ask`) : recherche hybride → prompt → réponse Gemini.
- **Mode agentique expérimental** (`POST /ask-agent`) : le modèle peut appeler
  l'outil de recherche plusieurs fois avant de répondre. L'interface affiche
  le nombre d'appels à l'outil. Les appels au modèle multiplient la latence ;
  cette latence n'a pas encore été optimisée.
- **Observabilité** : latence par étape (`retrieval` / `llm`), volume de requêtes,
  taux de refus hors-contexte, feedback utilisateur (👍/👎) — visualisés dans Grafana.
- **Évaluation quantitative & humaine** : Hit Rate / MRR, fusion RRF réglable,
  et revue automatique (LLM-as-a-Judge) avec référence texte en entrée du juge.

## 🏗️ Architecture

```mermaid
flowchart LR
    subgraph Ingestion["1. Pipeline d'ingestion"]
        PDF["📄 Code du Travail (PDF)"] --> EXT["extraction.py<br/>(découpage par article)"]
        EXT --> JSON["labor_code_chunks.json"]
        JSON --> EMB["Sentence-Transformers<br/>(MiniLM-L12-v2 · 384d)"]
        EMB --> ES[("🔍 Elasticsearch 8.4<br/>index: juris_maroc_vectors")]
    end
    subgraph Runtime["2. Requête & génération"]
        UI["💻 Interface Streamlit"] <-->|"POST /ask · POST /ask-agent<br/>POST /feedback"| API["⚡ FastAPI"]
        API --> BM25["BM25 (Top-20)"]
        API --> KNN["Vector k-NN (Top-20)"]
        BM25 & KNN --> RRF["Fusion RRF<br/>(Top-10 · k_rrf=1)"]
        RRF --> GEMINI["🧠 Gemini"]
        GEMINI -->|"mode RAG classique"| UI
        AGENT["🤖 Mode agentique<br/>(tool calling)"] -.->|"appelle l'outil search"| RRF
        AGENT --> GEMINI
        GEMINI --> UI
    end
    subgraph Ops["3. Observabilité"]
        API -->|"GET /metrics"| PROM["🔥 Prometheus"]
        PROM --> GRAF["📊 Grafana"]
    end
```
## ***📊 Évaluation (evaluation.py)***

Métriques mesurées sur 75 questions synthétiques générées à partir de 25 articles.
Ces questions ont également servi à régler les paramètres RRF : les résultats
sont donc un indicateur de développement, pas une mesure externe de généralisation.

Performance de recherche (Hit Rate / MRR)
Méthode	Hit Rate@5	MRR@5	Hit Rate@10	MRR@10
BM25 (lexical seul)	57,3 %	0,418	64,0 %	0,426
Recherche vectorielle (k-NN seul)	62,7 %	0,487	72,0 %	0,501
Hybrid RRF (k_rrf=60)	72,0 %	0,496	81,3 %	0,509
Hybrid RRF (k_rrf=1, mode courant)	74,7 %	0,553	81,3 %	0,563
Réglage RRF : k_rrf=1 sélectionné sur ce jeu synthétique (le meilleur Hit Rate@5
et MRR@5 sur le [1, 5, 10, 20, 40, 60] testé). Le tuner fusionne les résultats par
document Elasticsearch (_id), exactement comme la recherche réelle du service.

Latence médiane des composants (hors génération LLM) : BM25 23,6 ms ·
vectorielle 75,2 ms (incluant l'encodage de la requête) · combinaison ≈ 99,7 ms.

## LLM-as-a-Judge (échantillon de 20 réponses)

Le juge évalue la réponse générée par rapport au texte de référence de l'article,
pas uniquement par rapport au numéro d'article attendu. Les étiquettes sont des
notes automatiques d'un modèle, et non une mesure experte de justesse juridique.

Mode agentique
Mode secondaire par conception : l'assistant peut poursuivre la recherche via un outil
avant de répondre (trois appels à l'outil observés dans un exemple, 2,2 s de recherche
sur environ 48 s de latence totale pour cette requête unique). Il n'est pas un
chemin de production optimisé pour l'instant.

## 🗂️ Structure du projet

```text
├── LLM_RAG/
│   ├── extraction.py                # Découpage du PDF (Loi 65-99) par article
│   ├── ingest.py                    # Indexation Elasticsearch + embeddings
│   ├── rag_helper.py                # Moteur RAG hybride (BM25 + k-NN + RRF)
│   ├── app.py                       # Microservice FastAPI (/ask, /ask-agent, /feedback, /metrics)
│   ├── ui.py                        # Interface Streamlit (RAG classique / Agent)
│   ├── evaluation.py                # Évaluation quantitative + juge LLM
│   ├── AgenticLoopElasticRag.ipynb  # Notebook d'expérimentation du mode agentique
│   ├── ground_truth.json            # Jeu de questions synthétiques générées
│   ├── docker-compose.yaml          # Elasticsearch, Prometheus, Grafana
│   ├── prometheus.yml               # Scraping Prometheus
│   └── grafana_dashboard.json       # Modèle JSON du dashboard Grafana
└── README.md
```

---

## 🚀 Installation

### Prérequis
- **Docker & Docker Compose**
- **Python 3.12+** et [**uv**](https://github.com/astral-sh/uv)
- Clé API Gemini (`GEMINI_API_KEY` dans un fichier `LLM_RAG/.env` — ne jamais la commit)

### 1. Cloner et lancer l'infrastructure

```bash
cd LLM_RAG
docker compose up -d
```

### 2. Installer les dépendances et ingérer les données

```bash
uv sync
uv run --no-sync python ingest.py
```

### 3. Lancer l'API FastAPI et l'interface Streamlit

```bash
# Terminal 1 — API + /metrics Prometheus
cd LLM_RAG
uv run --no-sync uvicorn app:app --host 0.0.0.0 --port 8000 --reload

# Terminal 2 — Interface Streamlit
cd LLM_RAG
uv run --no-sync streamlit run ui.py
```

- **Interface :** `http://localhost:8501`
- **Docs API (Swagger) :** `http://localhost:8000/docs`
- **Prometheus :** `http://localhost:9090`
- **Grafana :** `http://localhost:3000` (`admin` / `admin`)

---

## 📡 API

| Endpoint | Description |
| :--- | :--- |
| `POST /ask` | RAG classique — retourne la réponse, les articles retrouvés et les latences |
| `POST /ask-agent` | Mode agentique (tool-calling) — retourne la réponse, les articles et le nombre d'appels à l'outil |
| `POST /feedback` | Enregistre le feedback utilisateur (`👍` / `👎`) |
| `GET /metrics` | Expose les métriques Prometheus |

## Aperçu de l'Application & Monitoring

![Interface Streamlit](LLM_RAG/Aperçu_de_Application.png)
## Dashboard d'Observabilité (Grafana & Prometheus)
![Interface Streamlit](LLM_RAG/grafana_dashboard.png)