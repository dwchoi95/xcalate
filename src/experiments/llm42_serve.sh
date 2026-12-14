#!/bin/bash
# Run LLM-42 (official code, --enable-llm42 3 with its artifact's launch
# flags) on the HumanEval prompt IDs of `run.py llm-42 prompts`: one server
# per model and session, each with a new Triton cache; requests one at a
# time, greedy, 1,024 new tokens, is_deterministic=True (`run.py llm-42
# client`). Started by `run.py llm-42 serve GPU BACKEND SESSION SLUG...`.
#
# Env (set by run.py): OUT (records and server logs), PROMPTS (prompt IDs),
# CLIENT (the client command). Optional: PY (python with LLM-42 installed),
# PORT, EXTRA (extra server flags, e.g. "--mem-fraction-static 0.6" on a
# shared GPU or "--context-length 4096").
set -u
GPU=$1 BACKEND=$2 SESSION=$3; shift 3
PY=${PY:-python3}; PORT=${PORT:-30000}
declare -A MODEL=(
  [tinyllama-1.1b]=TinyLlama/TinyLlama-1.1B-Chat-v1.0
  [gemma-2-2b]=google/gemma-2-2b-it
  [qwen2.5-coder-3b]=Qwen/Qwen2.5-Coder-3B-Instruct
  [phi4-mini]=microsoft/Phi-4-mini-instruct
  [qwen2.5-coder-7b]=Qwen/Qwen2.5-Coder-7B-Instruct
  [qwen2.5-coder-14b]=Qwen/Qwen2.5-Coder-14B-Instruct
)
mkdir -p "$OUT"
for slug in "$@"; do
  tag=$GPU-$slug-llm-42-$BACKEND-s$SESSION
  out=$OUT/$tag.jsonl
  if grep -qs '"record": "footer"' "$out"; then echo "skip $tag"; continue; fi
  rm -f "$out"
  cache=$(mktemp -d)/$tag; mkdir -p "$cache"
  TRITON_CACHE_DIR=$cache/triton $PY -m sglang.launch_server \
    --model-path "${MODEL[$slug]}" \
    --enable-deterministic-inference 0 --enable-llm42 3 \
    --llm42-window-size 64 --llm42-verify-batch-size 8 \
    --attention-backend "$BACKEND" --disable-radix-cache \
    --disable-chunked-prefix-cache --disable-overlap-schedule \
    --chunked-prefill-size -1 --random-seed 42 --port "$PORT" ${EXTRA:-} \
    > "$OUT/$tag.server.log" 2>&1 &
  pid=$!
  until curl -sf "localhost:$PORT/health_generate" > /dev/null; do
    sleep 5
    if ! kill -0 $pid 2> /dev/null; then
      echo "server died $tag $(date -Is)"; continue 2
    fi
  done
  echo "start $tag $(date -Is)"
  $CLIENT "$PROMPTS/$slug.json" "$out" --port "$PORT"
  echo "done $tag exit=$? $(date -Is)"
  kill $pid; wait $pid
  # The scheduler and detokenizer are child processes; free the GPU.
  pkill -9 -f "sglang::|sglang.launch_server" 2> /dev/null; sleep 5
done
