# RouteWise

A cost- and rate-limit-aware, two-stage LLM routing system that cascades queries between a small local model (`qwen3:1.7b` via Ollama) and cloud models (Groq / OpenRouter) under strict consumer hardware constraints (CPU-only, 8GB RAM).

## Key Results (Held-Out Test Set, n=80)

Evaluated on a stratified 400-prompt benchmark (MMLU, GSM8K, MBPP, IFEval) with deterministic automated graders and replayed live on a Windows 11 laptop (**AMD Ryzen 5 7430U, 8GB DDR4 RAM, CPU-only**):

| Strategy | Accuracy | Cloud Calls | Cloud Calls Saved | p50 Latency | p95 Latency |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Always Local (`qwen3:1.7b`, non-thinking) | 63.75% | 0 / 80 | 100.0% | 11.8s* | 28.9s* |
| **RouteWise Hybrid (Live Replay)** | **82.50%** | **32 / 80** | **60.0%** | **8.9s** | **28.7s** |
| Always Cloud (`openai/gpt-oss-120b` via Groq) | 93.75% | 80 / 80 | 0.0% | 2.2s* | 3.2s* |

*\*Baseline p50/p95 latencies reflect observed `local_hit` (n=48) and `direct_cloud` (n=17) distributions from the local hardware replay.*

* **Calibration:** `router_v1.joblib` (**67.9 KB**) achieves **ECE = 0.0746** (Stage 1) and **ECE = 0.0381** (Stage 2) on the held-out test set.
* **Latency Benefit on CPU-Only Hardware:** Stage 1 pre-routing (`17 / 80` direct cloud calls at `2.2s` p50) pulls overall median latency (`8.9s`) below pure local inference (`11.8s`).

![Accuracy vs. Cloud Escalation Rate](docs/assets/accuracy_vs_escalation.png)

![Local Hardware Latency by Route Path](docs/assets/local_latency_by_route.png)

---

## Architecture

RouteWise separates **decision logic** (`RouterPolicy`), **quota tracking** (`SlidingWindowRateLimiter`), **execution/failover** (`RouteWiseEngine`), and **attempt-level telemetry** (`TelemetryStore` in WAL-mode SQLite).

```mermaid
flowchart LR
    Req["CompletionRequest"] --> S1{"Stage 1 Pre-Router<br/>TF-IDF + Prompt Features"}
    S1 -->|"p < tau_1 & Quota OK"| Cloud["Cloud Provider<br/>Groq -> OpenRouter"]
    S1 -->|"p >= tau_1 or Exhausted"| Local["Local Ollama<br/>qwen3:1.7b, think=False"]
    Local --> S2{"Stage 2 Post-Verifier<br/>Hard Checks + Calibrated ML"}
    S2 -->|"Accept"| OutLocal["LOCAL_HIT"]
    S2 -->|"Escalate & Quota OK"| Cloud2["LOCAL_THEN_CLOUD"]
    S2 -->|"Quota Exhausted"| Deg["DEGRADED_LOCAL"]
    Cloud -->|"429 / Error"| Deg
    Cloud --> OutCloud["DIRECT_CLOUD"]
```

### Graceful Rate-Limit Degradation

* **`HEALTHY`:** Uses calibrated validation thresholds (`tau_stage1 = 0.571`, `tau_stage2 = 0.578`).
* **`TIGHT` (>= 80% of 60s RPM/TPM):** Shifts escalation thresholds down by `0.10` to keep borderline queries local and preserve cloud quota for the hardest prompts.
* **`EXHAUSTED` (or HTTP 429):** Fails over to secondary cloud (OpenRouter). If all cloud providers are unavailable, degrades gracefully to local Ollama (`DEGRADED_LOCAL`) instead of crashing.

---

## Offline Benchmark Audit (n=400)

Running all 400 prompts through both models before training revealed a non-intuitive capability profile for `qwen3:1.7b` (non-thinking):

| Category | Source | n | Local Acc | Cloud Acc | Cloud Rescues |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `code_reasoning` | `mbpp` (sanitized) | 75 | 50.7% | 85.3% | 28 |
| `factual_qa` | `mmlu` (all) | 150 | 54.0% | 90.0% | 59 |
| `math_reasoning` | `gsm8k` | 75 | 76.0% | 97.3% | 16 |
| `strict_format` | `IFEval` | 100 | 78.0% | 84.0% | 15 |
| **Overall** | — | **400** | **63.5%** | **89.0%** | **118** |

Contrary to naive "keep QA local, escalate math" heuristics, `qwen3:1.7b` performed strongly on grade-school math and formatting constraints but struggled on knowledge-heavy MMLU and Python code—motivating a data-driven router.

---

## Quickstart

### 1. Prerequisites

* Python 3.11+
* [Ollama](https://ollama.com/) installed locally with `qwen3:1.7b` pulled:
  ```powershell
  ollama pull qwen3:1.7b
  ```
* A free-tier Groq API key (and optionally an OpenRouter API key).

### 2. Setup

```powershell
git clone https://github.com/habibghulambheek/Routewise.git
cd Routewise
python -m venv .venv
.venv\Scripts\activate      # Windows
# source .venv/bin/activate # Linux/macOS
pip install -r requirements.txt
```

Create a `.env` file in the project root:

```env
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=qwen3:1.7b
GROQ_API_KEY=your_groq_key_here
GROQ_MODEL=openai/gpt-oss-120b
OPENROUTER_API_KEY=your_openrouter_key_here
OPENROUTER_MODEL=meta-llama/llama-3.3-70b-instruct:free
SQLITE_DB_PATH=artifacts/routewise.db
ROUTER_ARTIFACT_PATH=artifacts/router_v1.joblib
```

### 3. Run via CLI

```powershell
python -m scripts.cli "What is the capital of Japan? Reply in one word."
python -m scripts.cli "Write a Python function to check if a number is prime." --format code
```

### 4. Run via FastAPI

```powershell
uvicorn routewise.api:app --host 127.0.0.1 --port 8000
```

* `GET /v1/health` — Returns loaded router version, active providers, and live 60s quota snapshots.
* `POST /v1/complete` — Routes and executes a prompt with `calibrated_hybrid` (default) or `heuristic` policy.

### 5. Run Tests

```powershell
pytest -v
```

---

## Reproducing the Pipeline

```powershell
# 1. Build frozen 400-prompt stratified benchmark
python -m scripts.build_benchmark_prompts

# 2. Run offline sweep (recommended on Colab/Kaggle T4 GPU with Ollama)
python -m scripts.run_offline_sweep --cloud-delay 2.5

# 3. Train, calibrate, and export artifacts/router_v1.joblib
python -m scripts.train_router

# 4. Replay the 80-prompt held-out test set on local hardware
python -m scripts.run_local_replay --run-id local_replay_v1 --cloud-delay 2.0

# 5. Regenerate README charts
python -m scripts.plot_results
```

---

## Limitations & Engineering Trade-Offs

* **Sample size (n=400, test n=80):** On an 80-row test set, each prompt represents 1.25% accuracy. The calibrated classifier matches the domain-tuned heuristic on accuracy while adding calibrated probabilities (`ECE = 0.0381`) needed for dynamic quota thresholding.
* **Non-thinking local mode:** `qwen3:1.7b` is run with `think=False` because hidden reasoning tokens pushed CPU latency past 15s even on trivial prompts.
* **CPU-bound natural backpressure:** In the 15-prompt `rpm=3` stress drill, `quota=exhausted` triggered after the 3rd cloud call in 40s (on an easy math prompt accepted locally at `p=0.757`), and sequential CPU inference (~9–16s/prompt) allowed the 60s sliding window to refill before the 4th cloud-worthy prompt arrived—resulting in `4 / 15` cloud calls (`73.3%` saved) and `0` `DEGRADED_LOCAL` fallbacks. Hard `429` failover and `DEGRADED_LOCAL` paths are verified deterministically in `tests/test_engine.py`.
