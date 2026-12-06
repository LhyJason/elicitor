#!/usr/bin/env bash
#SBATCH --job-name=elicitor-m12-qwen4
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=01:30:00
#SBATCH --output=logs/%x-%j.log
# M12, exploratory (SPEC Q26): Qwen4-35B-A3B reads the answers of the acceptance job
# (cluster/m12_generic.sbatch, which must have finished) with travel's update prompt and the
# generic one, and is set beside qwen3:32b on the same answers. No threshold; never part of the
# M12 bar. Submit from the repo root:
#   cluster/submit.sh cluster/m12_qwen4.sbatch [experiment file] [output folder]
# Site settings (cluster/local.env): QWEN4_MODELS, a folder you can write to that holds the
# pulled model (the shared model folder is read-only); QWEN4_OLLAMA_DIR, optional, a folder with
# an `ollama` binary of version 0.40.21 or later, used when the module's is older.
# The job serves only the agent model: every simulator call must be a hit in the copied reply
# cache. If one is not, the simulator model is missing on this server and the run stops.
set -eo pipefail
export CONFIG="${1:-experiments/m12_qwen4.toml}"
out="${2:-results/m12_qwen4}"
base="results/m12_generic"
min_version="0.40.21"
source cluster/job_setup.sh
if [[ -n "${QWEN4_OLLAMA_DIR:-}" ]]; then export PATH="$QWEN4_OLLAMA_DIR:$PATH"; fi

# ---------------------------------------------------------------- preflight
stop() { echo "PREFLIGHT: $*" >&2; exit 1; }
for f in calibration.json answers.jsonl llm_cache.sqlite; do
    [[ -f "$base/$f" ]] || stop "$base/$f is missing: run cluster/m12_generic.sbatch first"
done
version=$(ollama --version 2>&1 | grep -oE '[0-9]+\.[0-9]+\.[0-9]+' | head -1)
echo "ollama $version at $(command -v ollama)"
if [[ -z "$version" || "$(printf '%s\n' "$min_version" "$version" | sort -V | head -1)" != "$min_version" ]]; then
    stop "ollama ${version:-unknown} is older than $min_version, the first that runs Qwen4; set QWEN4_OLLAMA_DIR in cluster/local.env"
fi
[[ -n "${QWEN4_MODELS:-}" && -d "$QWEN4_MODELS" ]] \
    || stop "QWEN4_MODELS (${QWEN4_MODELS:-unset}) is not a folder; set it in cluster/local.env and pull the model there"
# The model is served from a copy on the node's own disk. Qwen4 keeps a 13 GB per-layer token
# embedding table in CPU memory and reads it lazily through mmap; from the shared scratch file
# system those small reads ran at about 2 tokens per second (Qwen4 attempt 2, SPEC M12 row).
local_disk="${TMPDIR:-/tmp}"
need=$(du -sk "$QWEN4_MODELS" | cut -f1)
free=$(df -Pk "$local_disk" | awk 'NR == 2 {print $4}')
(( free > need + 4 * 1024 * 1024 )) \
    || stop "$local_disk has $(( free / 1048576 )) GB free; the model needs $(( need / 1048576 )) GB and 4 GB to spare"
models="$local_disk/ollama-qwen4-${SLURM_JOB_ID:-local}"
server=""
trap 'kill $server 2>/dev/null; wait $server 2>/dev/null; rm -rf "$models"' EXIT
start=$(date +%s)
cp -r "$QWEN4_MODELS" "$models"
echo "model copied to $models in $(( $(date +%s) - start )) s"
read -r MODEL NUM_CTX < <(python - "$CONFIG" <<'PY'
import sys, tomllib
with open(sys.argv[1], "rb") as f:
    llm = tomllib.load(f)["llm"]
print(llm["models"]["agent"], llm.get("num_ctx", 4096))
PY
)

port=$(python -c 'import socket; s = socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')
url="http://127.0.0.1:$port"
# LLAMA_ARG_THREADS reaches the llama-server that Ollama starts: by default it takes every core of
# the node, not the job's share.
CUDA_VISIBLE_DEVICES=0 OLLAMA_HOST="127.0.0.1:$port" OLLAMA_MODELS="$models" \
    LLAMA_ARG_THREADS="${SLURM_CPUS_PER_TASK:-8}" \
    OLLAMA_NUM_PARALLEL="${AGENT_PARALLEL:-4}" OLLAMA_MAX_LOADED_MODELS=1 OLLAMA_KEEP_ALIVE=-1 \
    OLLAMA_FLASH_ATTENTION=1 OLLAMA_CONTEXT_LENGTH="$NUM_CTX" OLLAMA_NOPRUNE=1 \
    ollama serve > "logs/ollama-${SLURM_JOB_ID:-local}-qwen4.log" 2>&1 &
server=$!
for _ in $(seq 1 120); do curl -sf "$url/api/tags" > /dev/null && break; sleep 1; done
curl -sf "$url/api/tags" > /dev/null || stop "ollama did not start within 120 s"

mkdir -p "$out"
# The model list goes through a file: standard input carries the Python program itself.
curl -sf "$url/api/tags" > "$out/tags.json" || stop "could not list the models of $url"
python - "$MODEL" "$version" "$out/model.json" "$out/tags.json" <<'PY'
import json, sys
model, version, path, tags = sys.argv[1:]
with open(tags, encoding="utf-8") as f:
    found = [m for m in json.load(f)["models"] if m["name"] == model]
if not found:
    sys.exit(f"PREFLIGHT: {model} is not in QWEN4_MODELS; pull it there first (ollama pull {model})")
info = {"model": model, "digest": found[0]["digest"], "size": found[0]["size"],
        "modified_at": found[0].get("modified_at"), "ollama_version": version}
open(path, "w", encoding="utf-8").write(json.dumps(info, indent=2) + "\n")
print(f"{model}: digest {info['digest']}, {info['size'] / 1e9:.1f} GB")
PY

start=$(date +%s)
curl -sf "$url/api/generate" -o /dev/null \
    -d "{\"model\": \"$MODEL\", \"keep_alive\": -1, \"options\": {\"num_ctx\": $NUM_CTX}}" \
    || stop "$MODEL failed to load"
echo "model loaded in $(( $(date +%s) - start )) s"
OLLAMA_HOST="127.0.0.1:$port" ollama ps
nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv

# Does the model honour think = false? One request as the client sends one: think, a JSON schema
# as format, a seed and the update role's token limit. Request and reply stay in $out.
python - "$MODEL" "$NUM_CTX" > "$out/think_probe_request.json" <<'PY'
import json, sys
model, num_ctx = sys.argv[1], int(sys.argv[2])
print(json.dumps({
    "model": model, "stream": False, "think": False,
    "format": {"type": "object", "properties": {"answer": {"type": "string"}},
               "required": ["answer"]},
    "options": {"temperature": 0, "seed": 0, "num_predict": 300, "num_ctx": num_ctx},
    "messages": [{"role": "user", "content": "Reply with JSON only: what is the capital of France?"}],
}))
PY
curl -s "$url/api/chat" -d @"$out/think_probe_request.json" > "$out/think_probe.json"
python - "$out/think_probe.json" <<'PY'
import json, sys
r = json.load(open(sys.argv[1], encoding="utf-8"))
if "error" in r:
    sys.exit("PREFLIGHT: the think probe failed: " + r["error"])
m = r.get("message", {})
thinking, content = m.get("thinking") or "", m.get("content", "")
print(f"think probe: content {content!r}; thinking {len(thinking)} characters; "
      f"{r.get('eval_count')} completion tokens; done_reason {r.get('done_reason')}")
if thinking or "<think>" in content:
    print("WARNING: the model thinks although think = false: expect cut-off replies "
          "(done_reason length), parse failures and many completion tokens per request")
PY

# ---------------------------------------------------------------- calibration
[[ -f "$out/llm_cache.sqlite" ]] || cp "$base/llm_cache.sqlite" "$out/llm_cache.sqlite"
# Both groups point at this server; it has no simulator model, so a cache miss stops the run.
export ELICITOR_SERVERS_AGENT="$url" ELICITOR_SERVERS_USER="$url"
start=$(date +%s)
elicitor calibrate "$CONFIG" --generic --workers 16 --out "$out"
wall=$(( $(date +%s) - start ))
echo "calibration: $wall s"

python - "$base" "$out" "$wall" <<'PY'
import json, sys
from pathlib import Path
from elicitor.calibration import compare_runs, format_comparison

base, out, wall = sys.argv[1], Path(sys.argv[2]), int(sys.argv[3])
result = compare_runs(base, out)
requests = sum((e["update_other"] or {}).get("requests", 0) for e in result["readers"].values())
result["other_requests_per_second"] = round(requests / wall, 3) if wall else None
(out / "comparison.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
print(format_comparison(result))
print(f"{requests} requests to {result['other']['models']['agent']} in {wall} s: "
      f"{result['other_requests_per_second']} per second")
print("exploratory: no threshold, not part of the M12 bar (SPEC Q26)")
PY
