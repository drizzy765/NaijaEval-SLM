# Team Responsibilities & Workflow Protocol

## Solo Owner
* **Agoro Oluwatimilehin** (`@oluwatimilehin`) — sole owner of eval, fine-tuning, and serving.

## Model Ownership Matrix
| Model Architecture | Lead Engineer | Primary Objective |
| :--- | :--- | :--- |
| `Qwen/Qwen2.5-3B-Instruct` | Agoro Oluwatimilehin | High-performance instruction following & Pidgin adaptation |
| `deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B` | Agoro Oluwatimilehin | Reasoning trajectory analysis in customer support queries |
| `meta-llama/Llama-3.2-3B-Instruct` | Agoro Oluwatimilehin | Standard English & Nigerian English baseline comparative |
| `microsoft/Phi-3.5-mini-instruct` | Agoro Oluwatimilehin | Memory-constrained efficiency baseline |

## Component Breakdown

### Eval Engine
* Lead developer of `src/evaluation/llm_judge.py` and bias mitigation tools.

### Dataset & Tokenization
* Sole dataset curator for `data/processed/` and token fertility analyzer.

### Training (Qwen/DeepSeek + Llama/Phi)
* Execute all QLoRA scripts (`configs/models/qwen2.5_3b.yaml`, `configs/models/llama3.2_3b.yaml`).

### Serving & Observability
* Own `src/serving/vllm_engine.py` and PagedAttention settings.
* Own `benchmarks/locustfile.py` and Prometheus/Grafana dashboard configurations.

### Dataset Policy
* All datasets in `data/raw/` and `data/processed/` are curated by the sole owner.

## Git Workflow Standards
* **Branches:**
  * `main`: Stable release code only.
  * `feature/eval-harness`
  * `feature/sft-pipeline`
  * `feature/vllm-serving`
* **Commit convention:** `feat:`, `fix:`, `docs:`, `eval:`, `perf:`.