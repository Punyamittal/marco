# MoE Critic-Router System

Implementation of the full architecture roadmap from your PDF, with all phases represented in one system:

- Phase 1: semantic tokenizer, rule-based router, 3 core experts, critic, guardrails
- Phase 2: learned gating router, load-balancing penalty, critic-guided re-routing
- Phase 3: explainability payloads + reward-based feedback update loop
- Phase 4: scale-oriented expert slots (`domain`, `summarizer`) and async fanout
- Phase 5: online policy adaptation with safety-gated feedback updates

## Run

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```

### Ollama setup (local models)

By default, experts try to use Ollama first and fall back to local stub logic if unavailable.

```bash
# start ollama server
ollama serve

# pull suggested models
ollama pull llama3.1:8b
ollama pull qwen2.5-coder:7b
ollama pull mistral:7b
ollama pull phi3:mini
```

Optional environment variables:

```bash
set OLLAMA_ENABLED=1
set OLLAMA_BASE_URL=http://127.0.0.1:11434
set OLLAMA_MODEL_REASONING=llama3.1:8b
set OLLAMA_MODEL_CODE=qwen2.5-coder:7b
set OLLAMA_MODEL_FACTUAL=llama3.1:8b
set OLLAMA_MODEL_DOMAIN=mistral:7b
set OLLAMA_MODEL_SUMMARIZER=phi3:mini
```

## Endpoints

- `GET /health`
- `POST /infer`
- `POST /feedback`
- `GET /phase-status`

## Evaluation metrics + synthetic data

- Synthetic benchmark data: `data/synthetic_eval.jsonl`
- Evaluator module: `app/evaluation.py`
- CLI runner: `scripts/run_evaluation.py`

Run evaluation:

```bash
python scripts/run_evaluation.py
```

Optional custom dataset:

```bash
python scripts/run_evaluation.py path\to\your_eval.jsonl
```

Example request:

```json
{
  "text": "Design a Python API for invoice generation",
  "metadata": {
    "session_id": "abc123"
  }
}
```

## Notes

- The project is complete at the architecture layer and runnable locally.
- Heavy production integrations (Ray, FAISS/Pinecone, SHAP/LIME, PPO libraries, ELK, Kubernetes) are represented with pluggable interfaces and lightweight local implementations so the system can run immediately without GPU/distributed setup.
# marco
