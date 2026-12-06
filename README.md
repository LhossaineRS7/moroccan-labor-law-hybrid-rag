# ⚖️ JurisMaroc IA — Assistant RAG hybride et agentique

Assistant documentaire expérimental permettant d’interroger le **Code du travail marocain (Loi n° 65-99)**. Le projet combine recherche hybride dans Elasticsearch, génération de réponses avec Gemini, API FastAPI, interface Streamlit et observabilité avec Prometheus et Grafana.

## Fonctionnalités

- **Extraction par article** du Code du travail afin de structurer les documents et de préserver le contexte légal.
- **Recherche hybride** dans Elasticsearch :
  - BM25 sur le texte et le numéro d’article (`article_number^2`) ;
  - recherche vectorielle k-NN sur des embeddings multilingues de 384 dimensions, générés avec `paraphrase-multilingual-MiniLM-L12-v2` ;
  - fusion des résultats avec Reciprocal Rank Fusion (RRF).
- **Mode RAG** (`POST /ask`) : recherche des articles, puis génération d’une réponse avec Gemini à partir du contexte récupéré.
- **Mode agentique** (`POST /ask-agent`) : Gemini peut appeler l’outil de recherche plusieurs fois avant de répondre. Le nombre d’appels est limité et l’API renvoie une trace indiquant les requêtes, les articles retrouvés et le temps de recherche.
- **Observabilité** avec Prometheus et Grafana : requêtes, latences par étape, réponses « Je n’ai pas l’information », feedback utilisateur et appels de l’outil de l’agent.
- **Évaluation** de la récupération, avec une comparaison BM25, recherche vectorielle et recherche hybride. Un mode optionnel LLM-as-a-Judge compare les réponses au texte de référence de l’article.

## Architecture

```mermaid
flowchart LR
    PDF["PDF du Code du travail"] --> EXT["extraction.py<br/>Découpage par article"]
    EXT --> JSON["labor_code_chunks.json"]
    JSON --> EMB["Sentence-Transformers<br/>Embeddings 384 dimensions"]
    EMB --> ES[("Elasticsearch")]

    UI["Interface Streamlit"] --> API["API FastAPI"]
    API --> BM25["Recherche BM25"]
    API --> VEC["Embeddings de la question"]
    VEC --> KNN["Recherche vectorielle k-NN"]
    ES --> BM25
    ES --> KNN
    BM25 --> RRF["Fusion RRF"]
    KNN --> RRF
    RRF --> GEMINI["Gemini"]

    GEMINI -->|"Réponse finale"| API
    GEMINI -->|"Appel de l'outil search"| API
    API -->|"Résultats de recherche"| GEMINI

    API -->|"GET /metrics"| PROM["Prometheus"]
    PROM --> GRAF["Grafana"]
```

## Évaluation de la recherche

Le benchmark de `evaluation.py` utilise **75 questions synthétiques**, générées à partir de **25 articles**. Pour chaque question, les métriques vérifient le rang de l’article attendu parmi les résultats.

| Méthode | Hit Rate@5 | MRR@5 | Hit Rate@10 | MRR@10 |
| :--- | ---: | ---: | ---: | ---: |
| BM25 | 57,3 % | 0,418 | 64,0 % | 0,426 |
| Recherche vectorielle k-NN | 62,7 % | 0,487 | 72,0 % | 0,501 |
| Hybride RRF (`k_rrf=60`) | 72,0 % | 0,496 | 81,3 % | 0,509 |
| Hybride RRF (`k_rrf=1`, configuration actuelle) | **74,7 %** | **0,553** | **81,3 %** | **0,563** |

Le paramètre `k_rrf=1` a été sélectionné sur ce même jeu de questions, en privilégiant le Hit Rate@5 puis le MRR@5. **Ces résultats sont exploratoires : ils mesurent la récupération d’articles sur un jeu synthétique utilisé pour le réglage, et non l’exactitude juridique des réponses.**

Après préchauffage, les temps médians observés localement pour les composants de recherche étaient :

- **BM25 :** 23,6 ms ;
- **recherche vectorielle, incluant l’encodage de la question :** 75,2 ms ;
- **composants BM25 et vectoriels combinés :** environ 99,7 ms.

Ces mesures concernent la recherche, **pas le temps total de génération de la réponse**.

## Évaluation exploratoire du mode agentique

`agent_evaluation.py` permet de comparer le RAG classique et le mode agentique sur des questions issues du jeu synthétique. Lors d’un premier essai sur **10 questions**, les résultats observés étaient :

| Mode | Hit Rate@5 | Hit Rate@10 | MRR@10 |
| :--- | ---: | ---: | ---: |
| RAG classique | 70 % | 80 % | 0,592 |
| RAG agentique | 60 % | 80 % | 0,485 |

Dans cet essai, le mode agentique a effectué en moyenne **un appel à l’outil de recherche par question**. Cet échantillon est trop petit pour conclure qu’un mode est globalement meilleur.

Une trace distincte montre l’agent reformulant sa recherche en trois appels et retrouvant l’article 232 au troisième. C’est un exemple de comportement observé, pas une mesure générale de fiabilité.

Le mode LLM-as-a-Judge de `evaluation.py` est optionnel. Il fournit au juge le texte complet de l’article de référence ; ses résultats restent des évaluations automatiques exploratoires et ne constituent pas une validation juridique experte.

## Captures d’écran

### Interface Streamlit

![Interface de JurisMaroc IA](LLM_RAG/interface_streamlit.png)

### Dashboard Grafana

![Dashboard Grafana](LLM_RAG/grafana_dashboard.png)

## 🗂️ Structure du projet

```text
├── README.md
└── LLM_RAG/
    ├── extraction.py                # Extraction et découpage par article
    ├── ingest.py                    # Embeddings et indexation Elasticsearch
    ├── rag_helper.py                # Recherche BM25, k-NN et fusion RRF
    ├── app.py                       # API FastAPI
    ├── ui.py                        # Interface Streamlit
    ├── evaluation.py                # Évaluation de la recherche et LLM-as-a-Judge
    ├── agent_evaluation.py          # Comparaison RAG classique / agentique
    ├── AgenticLoopElasticRag.ipynb  # Expérimentation de la boucle agentique
    ├── ground_truth.json            # Questions synthétiques
    ├── docker-compose.yaml          # Elasticsearch, Prometheus et Grafana
    ├── prometheus.yml               # Configuration du scraping Prometheus
    ├── grafana_dashboard.json       # Dashboard Grafana à importer
    ├── interface_streamlit.png      # Capture de l’interface
    └── grafana_dashboard.png        # Capture du dashboard
```

Le PDF source et le fichier généré `labor_code_chunks.json` peuvent ne pas être présents dans le dépôt. Si les données ne sont pas disponibles localement, placez le PDF au chemin attendu par `extraction.py`, puis exécutez l’extraction avant l’indexation.

## Installation

### Prérequis

- Docker et Docker Compose ;
- Python 3.12 ou plus récent ;
- [uv](https://github.com/astral-sh/uv) ;
- une clé API Gemini.

### 1. Cloner le dépôt

```bash
git clone https://github.com/lhossaineRS7/moroccan-labor-law-hybrid-rag.git
cd moroccan-labor-law-hybrid-rag/LLM_RAG
```

### 2. Configurer la clé Gemini

Créez un fichier `.env` dans `LLM_RAG/` :

```env
GEMINI_API_KEY=votre_cle_api_gemini
```

**Ne commitez jamais le fichier `.env` ni votre clé API.**

### 3. Installer les dépendances et démarrer l’infrastructure

```bash
uv sync
docker compose up -d
```

### 4. Extraire et indexer les données

Si `labor_code_chunks.json` n’est pas disponible, placez le PDF au chemin configuré dans `extraction.py`, puis exécutez :

```bash
uv run --no-sync python extraction.py
uv run --no-sync python ingest.py
```

Si le fichier de données est déjà présent, exécutez uniquement l’indexation :

```bash
uv run --no-sync python ingest.py
```

### 5. Démarrer FastAPI et Streamlit

Dans un premier terminal, depuis `LLM_RAG/` :

```bash
uv run --no-sync uvicorn app:app --host 0.0.0.0 --port 8000 --reload
```

Dans un second terminal, depuis `LLM_RAG/` :

```bash
uv run --no-sync streamlit run ui.py
```

- **Interface Streamlit :** http://localhost:8501
- **Documentation API Swagger :** http://localhost:8000/docs
- **Prometheus :** http://localhost:9090
- **Grafana :** http://localhost:3000

Le dashboard Grafana fourni en JSON peut être importé depuis l’interface Grafana.

## API

| Endpoint | Description |
| :--- | :--- |
| `POST /ask` | RAG classique : réponse, articles retrouvés et latences |
| `POST /ask-agent` | Mode agentique : réponse, articles, nombre d’appels et trace des recherches |
| `POST /feedback` | Enregistrement du feedback utilisateur (`up` / `down`) |
| `GET /metrics` | Exposition des métriques Prometheus |

Exemple d’appel au RAG classique :

```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question":"Quelle est la durée légale hebdomadaire du travail ?"}'
```

## Lancer les évaluations

Évaluation de la recherche, sans appel à Gemini :

```bash
uv run --no-sync python evaluation.py --mode retrieval
```

Évaluation optionnelle avec LLM-as-a-Judge — nécessite une clé Gemini et consomme des appels API :

```bash
uv run --no-sync python evaluation.py --mode judge --judge-count 20
```

Comparaison exploratoire du mode classique et du mode agentique — nécessite que FastAPI soit démarré :

```bash
uv run --no-sync python agent_evaluation.py --mode both --limit 10 --fresh
```

Les résultats détaillés de ces scripts sont enregistrés dans des fichiers JSON locaux.

