#!/bin/bash
#
# Slovenian LLM eval against any OpenAI-compatible API (LM Studio, vLLM, OpenWebUI...).
# No models are loaded locally: tasks run against the server's /v1 endpoints.
#
# Usage:
#   API_BASE=http://10.190.x.x:1234/v1 ./run-eval.sh          # interactive model selection
#   MODELS="gams3,qwen" API_BASE=... ./run-eval.sh            # non-interactive
#   LIMIT=100 ./run-eval.sh                                   # quick run: N samples per task
#
set -euo pipefail

API_BASE="${API_BASE:-http://localhost:1234/v1}"
API_KEY="${API_KEY:-lm-studio}"
BATCH_SIZE="${BATCH_SIZE:-1}"
NUM_CONCURRENT="${NUM_CONCURRENT:-4}"
LIMIT="${LIMIT:-}"
DEFAULT_MC_TASKS="sl_arc_challenge,sl_arc_easy,sl_boolq,sl_hellaswag,sl_nq_open,sl_openbookqa,sl_piqa,sl_triviaqa,sl_winogrande"
DEFAULT_GEN_TASKS="sl_triviaqa,sl_nq_open,sl_arc_easy_gen,sl_arc_challenge_gen,sl_boolq_gen,sl_hellaswag_gen,sl_openbookqa_gen,sl_piqa_gen,sl_winogrande_gen"
TASKS="${TASKS:-$DEFAULT_MC_TASKS}"
FORCE_MODE="${FORCE_MODE:-}"   # "mc" or "gen" to skip the automatic probe
CONF_FILE="$(dirname "$0")/models.conf"

# --- discover models available on the server -------------------------------
echo "Querying $API_BASE/models ..."
models_json=$(curl -sf -H "Authorization: Bearer $API_KEY" "$API_BASE/models") \
    || { echo "ERROR: could not reach $API_BASE - is the server running and API_BASE correct?"; exit 1; }

mapfile -t available < <(python3 -c '
import json, sys
for m in json.load(sys.stdin)["data"]:
    print(m["id"])
' <<< "$models_json")

if [ "${#available[@]}" -eq 0 ]; then
    echo "ERROR: server reports no models loaded."
    exit 1
fi

# --- tokenizer lookup from models.conf --------------------------------------
tokenizer_for() {
    local id lower line
    id="$1"
    lower="$(echo "$id" | tr '[:upper:]' '[:lower:]')"
    line=$(awk -F'|' -v id="$lower" 'index(id, tolower($1)) > 0 { print; exit }' "$CONF_FILE")
    [ -n "$line" ] || return 1
    cut -d'|' -f2 <<< "$line"
}

# --- resolve available models to tokenizers ---------------------------------
declare -A tok_of=()
declare -a runnable=()
for id in "${available[@]}"; do
    if tok=$(tokenizer_for "$id"); then
        runnable+=("$id")
        tok_of["$id"]="$tok"
    else
        echo "WARNING: no tokenizer mapping for '$id' - add a line to models.conf to include it."
    fi
done

if [ "${#runnable[@]}" -eq 0 ]; then
    echo "ERROR: none of the server models has a tokenizer mapping in models.conf."
    exit 1
fi

# --- select models -----------------------------------------------------------
declare -a selected=()
if [ -n "${MODELS:-}" ]; then
    IFS=',' read -ra wanted <<< "$MODELS"
    for w in "${wanted[@]}"; do
        w_lower="$(echo "$w" | tr '[:upper:]' '[:lower:]' | tr -d '[:space:]')"
        for id in "${runnable[@]}"; do
            id_lower="$(echo "$id" | tr '[:upper:]' '[:lower:]')"
            if [[ "$id_lower" == *"$w_lower"* ]]; then
                selected+=("$id")
                break
            fi
        done
    done
else
    echo
    echo "Models available on the server:"
    i=1
    for id in "${runnable[@]}"; do
        echo "  $i) $id   (tokenizer: ${tok_of[$id]})"
        i=$((i + 1))
    done
    echo
    read -rp "Select models to test (comma-separated numbers, or 'all'): " choice
    if [ "$choice" == "all" ]; then
        selected=("${runnable[@]}")
    else
        IFS=',' read -ra picks <<< "$choice"
        for p in "${picks[@]}"; do
            p="$(echo "$p" | tr -d '[:space:]')"
            if [[ "$p" =~ ^[0-9]+$ ]] && [ "$p" -ge 1 ] && [ "$p" -le "${#runnable[@]}" ]; then
                selected+=("${runnable[$((p - 1))]}")
            else
                echo "Ignoring invalid selection: $p"
            fi
        done
    fi
fi

if [ "${#selected[@]}" -eq 0 ]; then
    echo "Nothing selected - exiting."
    exit 1
fi

# --- probe: does the server support echo+logprobs (needed for likelihood scoring)? ---
# If not, fall back to generative versions of the multiple-choice tasks
# (model answers with a letter, scored by exact match).
gen_mode=0
case "$FORCE_MODE" in
    gen) gen_mode=1 ;;
    mc)  gen_mode=0 ;;
    *)
        echo
        echo "Probing $API_BASE/completions for echo+logprobs support ..."
        probe_code=$(curl -s -o /tmp/lmeval_probe.json -w "%{http_code}" -X POST \
            -H "Authorization: Bearer $API_KEY" -H "Content-Type: application/json" \
            -d "{\"model\":\"${selected[0]}\",\"prompt\":\"Test.\",\"max_tokens\":1,\"temperature\":0,\"echo\":true,\"logprobs\":1}" \
            "$API_BASE/completions" || echo "000")
        probe_ok=0
        if [ "$probe_code" == "200" ]; then
            python3 -c 'import json; d=json.load(open("/tmp/lmeval_probe.json")); lp=(d.get("choices") or [{}])[0].get("logprobs") or {}; assert lp.get("token_logprobs") is not None' 2>/dev/null && probe_ok=1
        fi
        if [ "$probe_ok" -eq 1 ]; then
            echo "  -> supported: using loglikelihood scoring (higher fidelity)."
        else
            echo "  -> NOT supported: falling back to generative multiple-choice tasks."
            echo "     (Likelihood scoring needs echo+logprobs; scores will use letter answers + exact match.)"
            gen_mode=1
        fi
        rm -f /tmp/lmeval_probe.json
        ;;
esac

if [ "$gen_mode" -eq 1 ] && [ "$TASKS" == "$DEFAULT_MC_TASKS" ]; then
    TASKS="$DEFAULT_GEN_TASKS"
fi

echo
echo "Will evaluate: ${selected[*]}"
[ "$gen_mode" -eq 1 ] && echo "Mode: generative fallback (multiple choice answered by letter, exact match)"
[ -n "$LIMIT" ] && echo "LIMIT is set: only $LIMIT samples per task (quick run, NOT comparable to full scores)"

dt_str=$(date '+%Y-%m-%dT%H-%M-%S')
output_path="./output/$dt_str"
mkdir -p "$output_path"

export OPENAI_API_KEY="$API_KEY"

for model_id in "${selected[@]}"; do
    tok="${tok_of[$model_id]}"
    safe_id="$(echo "$model_id" | tr '/' '_')"
    model_out="$output_path/$safe_id"
    mkdir -p "$model_out"
    model_args="base_url=$API_BASE,tokenizer=$tok,tokenized_requests=False,num_concurrent=$NUM_CONCURRENT,max_retries=3"

    args=(
        --model local-completions
        --model_args "$model_args"
        --tasks "$TASKS"
        --include_path tasks_sl
        --batch_size "$BATCH_SIZE"
        --output_path "$model_out"
        --log_samples
    )
    [ -n "$LIMIT" ] && args+=(--limit "$LIMIT")

    echo "##################################################"
    echo "Model:     $model_id"
    echo "Endpoint:  $API_BASE"
    echo "Tokenizer: $tok"
    echo "Datetime:  $dt_str"
    echo "##################################################"

    lm_eval "${args[@]}"
done

echo
echo "Finished running eval for all selected models"
echo "Output path: $output_path"
if [ "$gen_mode" -eq 1 ]; then
    echo "Next: python process_results.py --results_dir $output_path --tasks auto"
else
    echo "Next: python process_results.py --results_dir $output_path"
fi
