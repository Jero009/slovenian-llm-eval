# Slovenian LLM Eval

Evaluates language models on benchmarks translated into Slovenian, **served over an
OpenAI-compatible API** (LM Studio, vLLM, OpenWebUI, llama.cpp server, ...). No models
are downloaded or loaded locally: the harness talks to the server's `/v1` endpoints and
discovers the available models live.

Built on EleutherAI's [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness),
extending [gordicaleksa/serbian-llm-eval](https://github.com/gordicaleksa/serbian-llm-eval).
Benchmark data: [cjvt/slovenian-llm-eval](https://huggingface.co/datasets/cjvt/slovenian-llm-eval).

## Tasks

| Task | Type | Metric |
|---|---|---|
| ARC Challenge / Easy | multiple choice | acc, acc_norm |
| BoolQ | multiple choice | acc |
| HellaSwag | multiple choice | acc, acc_norm |
| OpenBookQA | multiple choice | acc, acc_norm |
| PIQA | multiple choice | acc, acc_norm |
| Winogrande | multiple choice | acc |
| TriviaQA | generative | exact_match |
| NQ Open | generative | exact_match |

## Requirements

Any computer with Python **3.10 or 3.11** and `pip`. No conda/anaconda needed, and no
GPU: the evaluated models stay on the server, this machine only talks to it.

> Avoid Python 3.14 for now: `sentencepiece` has no wheels for it and fails to build.
> Check with `python3 --version`; on Ubuntu install 3.11 with
> `sudo apt install python3.11 python3.11-venv` if needed.

## Setup

```bash
git clone https://github.com/Jero009/slovenian-llm-eval.git
cd slovenian-llm-eval

python3.11 -m venv .venv            # plain venv from the Python standard library
source .venv/bin/activate
pip install -r requirements.txt     # downloads torch, ~2 GB, be patient
```

## Running

Start LM Studio on the model server, load the models you want to compare, and enable
its local server (default `http://<server-ip>:1234/v1`), then:

```bash
API_BASE=http://10.190.x.x:1234/v1 ./run-eval.sh
```

The script queries the server, lists its loaded models, and asks which ones to test
(comma-separated numbers or `all`). It maps each model to a tokenizer from
`models.conf` and runs the 9 tasks.

Useful variants:

```bash
MODELS="gams3,qwen" API_BASE=... ./run-eval.sh   # non-interactive selection
LIMIT=100 API_BASE=... ./run-eval.sh             # quick smoke run, NOT comparable scores
TASKS=sl_triviaqa,sl_nq_open ./run-eval.sh       # subset of tasks
```

Then summarize and plot:

```bash
python process_results.py --results_dir output/<timestamp>       # writes results_parsed.csv
MPLBACKEND=Agg python plot_results.py --input_file results_parsed.csv
```

## Configuration

Environment variables (all optional):

| Var | Default | Meaning |
|---|---|---|
| `API_BASE` | `http://localhost:1234/v1` | server base URL |
| `API_KEY` | `lm-studio` | bearer token, if the server needs one |
| `BATCH_SIZE` | `1` | keep 1 unless the server accepts prompt arrays |
| `NUM_CONCURRENT` | `4` | parallel requests to the server |
| `LIMIT` | full dataset | samples per task (testing only) |
| `TASKS` | all 9 | comma-separated task list |
| `MODELS` | interactive | comma-separated substrings of server model ids |

`models.conf` maps server model ids (case-insensitive substring match) to HuggingFace
tokenizers. The tokenizer is the only thing pulled from the Hub (a few MB, no model
weights); lm-eval needs it to split context from continuation when scoring
multiple-choice tasks. If a server model has no line here, it is skipped with a
warning instead of failing the run. Format:

```
qwen3.5-9b|Qwen/Qwen3.5-9B
gams3-12b|cjvt/GaMS3-12B-Instruct
```

Note: the `google/gemma-*` tokenizer repos are gated on the Hub; you need a free HF
account + `huggingface-cli login`, or point that line at an ungated mirror.

## Troubleshooting

- **No logprobs support on the server**: run-eval.sh probes the server with a tiny
  echo+logprobs request before the run. If the server rejects it, it automatically
  switches to generative versions of the 7 multiple-choice tasks (`*_gen` tasks: the
  model answers with a letter, scored by exact match). You can force a mode with
  `FORCE_MODE=mc` or `FORCE_MODE=gen`. Note the two scoring methods are not directly
  comparable to each other; within one mode, models are comparable. In fallback mode,
  summarize with `--tasks auto`. Plot with e.g.
  `--metrics sl_arc_easy_gen_exact_match,sl_triviaqa_exact_match`.

- **`echo`/`logprobs` errors during a run**: the 7 multiple-choice tasks need the
  completions endpoint to support `echo=true` with `logprobs`. vLLM supports this;
  LM Studio depends on version (try updating it). The runner probes for this and
  falls back automatically (see above).
- **Server not reachable**: check `curl http://<server>:1234/v1/models` from the
  machine running the eval. Windows firewall on the model server is a common blocker.
- **Matplotlib hangs or saves no plot**: use `MPLBACKEND=Agg` (headless machines have
  no GUI for the plot window).

## Legacy: local HuggingFace models

`run-eval-hf.sh` is the original workflow (loading HF model weights locally with
`--model hf` and `--device cuda`). Use it only when evaluating a model that is not
served behind an API.
