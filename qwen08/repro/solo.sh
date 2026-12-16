#!/usr/bin/env bash
set -eu
llama/llama-server -m Qwen3.5-0.8B-Q4_K_M.gguf --mmproj mmproj-F16.gguf --offline --host 127.0.0.1 --port 18689 --reasoning off -ngl 0 --parallel 1 -c 2048 -t 6 -tb 6 -a dq --image-min-tokens 48 --image-max-tokens 1400 >server-solo.log 2>&1 &
server=$!
trap 'kill "$server" || true' EXIT
for t in {1..60}; do
  if curl --noproxy '*' --silent --fail 127.0.0.1:18689/health > /dev/null; then break; fi
  sleep .5
done
python3 repro/solo.py "$@"

