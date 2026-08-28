![Project Banner](docs/readme-agent/banner.svg)

## Marco

Implementation of the full architecture roadmap from your PDF, with all phases represented in one system:

- Phase 1: semantic tokenizer, rule-based router, 3 core experts, critic, guardrails
- Phase 2: learned gating router, load-balancing penalty, critic-guided re-routing
- Phase 3: explainability payloads + reward-based feedback update loop
- Phase 4: scale-oriented expert slots (`domain`, `summarizer`) and async fanout
- Phase 5: online policy adaptation with safety-gated feedback updates

## Overview

Marco is an implementation of the full architecture roadmap, representing all phases in a unified system. The project is complete at the architecture layer and runnable locally. Heavy production integrations (Ray, FAISS/Pinecone, SHAP/LIME, PPO libraries, ELK, Kubernetes) are represented with pluggable interfaces and lightweight local implementations so the system can run immediately without GPU/distributed setup.

## Getting Started

This project requires Python and uses `pip` for dependency management.

### Installation

1. **Install Dependencies:**
```bash
pip install -r requirements.txt
```

### Running the System (API)

To run the main API server:
```bash
python -m venv .venv
.venv\Scripts\activate
uvicorn app.main:app --reload
```

### Local Model Setup (Ollama)

By default, experts try to use Ollama first and fall back to local stub logic if unavailable.

**Start Ollama Server:**
```bash
# start ollama server
ollama serve
```

**Pull Suggested Models:**
```bash
# pull suggested models
ollama pull llama3.1:8b
ollama pull qwen2.5-coder:7b
ollama pull mistral:7b
ollama pull phi3:mini
```

**Optional Environment Variables:**
```bash
set OLLAMA_ENABLED=1
set OLLAMA_BASE_URL=http://127.0.0.1:11434
set OLLAMA_MODEL_REASONING=llama3.1:8b
set OLLAMA_MODEL_CODE=qwen2.5-coder:7b
set OLLAMA_MODEL_FACTUAL=llama3.1:8b
set OLLAMA_MODEL_DOMAIN=mistral:7b
set OLLAMA_MODEL_SUMMARIZER=phi3:mini
```

## API Endpoints

The system exposes the following endpoints:

- `GET /health`
- `POST /infer`
- `POST /feedback`
- `GET /phase-status`

**Example Request (`POST /infer`):**
```json
{
  "text": "Design a Python API for invoice generation",
  "metadata": {
    "session_id": "abc123"
  }
}
```

## Evaluation

This section details how to run the system's evaluation metrics using synthetic data.

- **Synthetic Benchmark Data:** `data/synthetic_eval.jsonl`
- **Evaluator Module:** `app/evaluation.py`
- **CLI Runner:** `scripts/run_evaluation.py`

**Run Evaluation (Synthetic Data):**
```bash
python scripts/run_evaluation.py
```

**Run Evaluation (Custom Dataset):**
```bash
python scripts/run_evaluation.py path\to\your_eval.jsonl
```

## Project Structure

The repository is organized as follows:

- `app/`: Core application logic (includes `main.py`, `evaluation.py`, `pipeline.py`, etc.).
- `data/`: Contains synthetic evaluation data (`synthetic_eval.jsonl`).
- `scripts/`: Contains utility scripts, such as `run_evaluation.py`.
- `tests/`: Unit and integration tests for the system.

## Setup Guide

### Backend Setup

```bash

python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

### Running the Application

1. **Install Python dependencies**

```bash
pip install -r requirements.txt

```

## System Architecture

High-level system design, data flows, API map, and workflow pipelines derived from the repository structure.

### System Architecture

```mermaid
graph TB
    subgraph Client["Client Layer"]
        user["User / Operator"]
        api_client["API / CLI Client"]
    end

    subgraph Core["app/ — Application Core"]
        __init__["__init__.py"]
        evaluation["evaluation.py"]
        main["main.py"]
        schemas["schemas.py"]
        pipeline["pipeline.py"]
    end

    subgraph Data["Data & Artifacts"]
        datasets["Datasets · JSON · CSV"]
    end

    subgraph Charts["Metrics & Dashboard Charts"]
        risk_trajectory["Risk trajectory chart"]
        attack_stats["Attack detection stats"]
        eval_metrics["Evaluation metrics"]
        benchmark_p99["Benchmark p99 chart"]
    end

    user --> api_client
    api_client --> __init__
    __init__ --> evaluation --> main --> schemas --> pipeline
    pipeline --> risk_trajectory
    risk_trajectory --> user
```

### Data Flow & Charts Pipeline

```mermaid
flowchart LR
    U["User / Event"] --> IN["Untrusted Input"]

    subgraph Pipeline["Processing Pipeline"]
        p0["  Init  "]
        p1["Evaluation"]
        p2["Main"]
        p3["Schemas"]
        p4["Pipeline"]
        p0 --> p1
        p1 --> p2
        p2 --> p3
        p3 --> p4
    end

    subgraph Metrics["Metrics & Chart Feeds"]
        risk_trajectory["Risk trajectory chart"]
        attack_stats["Attack detection stats"]
        eval_metrics["Evaluation metrics"]
        benchmark_p99["Benchmark p99 chart"]
    end

    IN --> p0
    p4 --> OUT["Authorized Output"]
    OUT --> U
    p4 --> risk_trajectory
    risk_trajectory --> U
```

### Component & API Map

```mermaid
graph LR
    subgraph App["app Components"]
        __init__["__init__<br/>  Init  "]
        evaluation["evaluation<br/>Evaluation"]
        main["main<br/>Main"]
        schemas["schemas<br/>Schemas"]
        pipeline["pipeline<br/>Main orchestrator"]
    end
    __init__ --> evaluation
    evaluation --> main
    main --> schemas
    schemas --> pipeline
```

### Application Page Map

```mermaid
mindmap
  root((marco))
    Core
      __init__
      evaluation
      main
      schemas
      pipeline
```
