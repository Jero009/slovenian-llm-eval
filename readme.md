## Slovenian LLM Evaluation

**Slovenian LLM Eval** is a tool designed to evaluate language models on benchmarks translated into Slovenian. It builds upon EleutherAI's [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness) and extends the work of [gordicaleksa/serbian-llm-eval](https://github.com/gordicaleksa/serbian-llm-eval), which was based on an earlier version of the `lm-evaluation-harness`.

The translated benchmark tasks used in this repository are available in the [cjvt/slovenian-llm-eval](https://huggingface.co/datasets/cjvt/slovenian-llm-eval) dataset.


### Currently Supported Tasks:
- ARC Challenge
- ARC Easy
- BoolQ
- HellaSwag
- NQ Open
- OpenBookQA
- PIQA
- TriviaQA
- Winogrande


### Running against an OpenAI-compatible API (LM Studio, vLLM, OpenWebUI...)

The models are NOT loaded locally. The harness talks to any server exposing the
OpenAI `/v1` API. Model discovery is live: the runner queries `/v1/models`, you
select which models to test, and nothing is hardcoded.

```bash
# 1. Environment
conda create -n lmeval python=3.10 -y
conda activate lmeval
pip install -r requirements.txt

# 2. Point the runner at your server (LM Studio default is http://localhost:1234/v1)
API_BASE=http://<server>:1234/v1 ./run-eval.sh

#    - it lists the models the server has loaded and you pick by number (or 'all')
#    - non-interactive: MODELS="gams3,qwen" API_BASE=... ./run-eval.sh
#    - quick smoke run (NOT comparable to full scores): LIMIT=100 API_BASE=... ./run-eval.sh

# 3. Process and plot
python process_results.py --results_dir output/<timestamp>
python plot_results.py --input_file results_parsed.csv
```

#### Configuration

- `models.conf` maps each server model id (case-insensitive substring match) to
  a HuggingFace tokenizer id. The tokenizer is the only thing downloaded from
  the Hub (a few MB, no weights) and is required because lm-eval must split
  context from continuation when scoring multiple-choice tasks. Add a line if
  you host a model not covered there.
- Env vars: `API_BASE` (default `http://localhost:1234/v1`), `API_KEY`,
  `BATCH_SIZE` (default 1; larger batching requires the server to accept
  arrays of prompts), `NUM_CONCURRENT` (default 4), `LIMIT`, `TASKS`, `MODELS`.

#### Server requirements

- `/v1/models` and `/v1/completions` endpoints.
- The 7 multiple-choice tasks (ARC, BoolQ, HellaSwag, OpenBookQA, PIQA,
  Winogrande) are scored via loglikelihood, which needs the completions
  endpoint to support `echo=true` with `logprobs` (vLLM and recent LM Studio
  do; some proxies do not). If a server does not support this, only the two
  generative tasks (TriviaQA, NQ Open) will score correctly.

### Legacy: local HuggingFace models

The original workflow (loading HF models with `--model hf` and `--device cuda`)
is preserved in `run-eval-hf.sh` if you need to evaluate a model that is not
served behind an API.
