#!/usr/bin/env bash
#SBATCH --job-name=elicitor-m12-generic
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.log
# M12 job (SPEC Q26): the M5 calibration of travel's dev personas (experiments/m5_smoke.toml),
# every answer read by travel's update prompt and by the generic one. One GPU (48 GB) and one
# Ollama server that holds one model at a time: llama3.3 70B while the simulator answers, then
# qwen3:32b while both prompts read. Submit from the repo root:
#   cluster/submit.sh cluster/m12_generic.sbatch [experiment file] [output folder]
# A later attempt (after a prompt revision) goes into a new folder and starts from the first
# attempt's reply cache, so it reads the same answers:
#   cluster/submit.sh cluster/m12_generic.sbatch experiments/m5_smoke.toml results/m12_generic_2
set -eo pipefail
export CONFIG="${1:-experiments/m5_smoke.toml}"
out="${2:-results/m12_generic}"
first="results/m12_generic"
export AGENT_GPUS=0 AGENT_PARALLEL=4 SHARED_MAX_LOADED=1
source cluster/job_setup.sh
source cluster/serve_models.sh
trap stop_models EXIT

if [[ "$out" != "$first" && ! -f "$out/llm_cache.sqlite" && -f "$first/llm_cache.sqlite" ]]; then
    mkdir -p "$out"
    cp "$first/llm_cache.sqlite" "$out/llm_cache.sqlite"
    echo "reply cache copied from $first"
fi
sha256sum "$CONFIG" data/travel/backstories.jsonl data/travel/prompts/update.txt \
    src/elicitor/prompts/update.txt

start=$(date +%s)
elicitor calibrate "$CONFIG" --generic --workers 16 --out "$out"
echo "calibration: $(( $(date +%s) - start )) s"
OLLAMA_HOST="${ELICITOR_SERVERS_AGENT#http://}" ollama ps

# The frozen bar of SPEC Q26, read from calibration.json. Exit status 0 either way: the
# verdict is in the log and in the file.
python - "$out/calibration.json" <<'PY'
import json, sys

r = json.load(open(sys.argv[1], encoding="utf-8"))
bar = {"open": 0.96, "choice": 0.94, "yesno": 0.82}
ok = True
for kind, low in bar.items():
    rho = r["rho"]["llm_generic"][kind]["rho"]
    travel = r["rho"]["llm"][kind]["rho"]
    passed = rho >= low
    ok &= passed
    print(f"{kind:<7} generic {rho:.4f} (bar {low:.2f}) {'pass' if passed else 'FAIL'};"
          f" travel's prompt {travel:.4f}")
update = r["llm_generic"]["roles"]["update"]
rate = update["parse_failures"] / update["attempts"] if update["attempts"] else 0.0
ok &= rate < 0.01
print(f"parse failures of the generic reader: {update['parse_failures']} / {update['attempts']}"
      f" attempts = {rate:.2%} (bar < 1%), failed calls {update['failed_calls']}")
print("SPEC Q26 bar:", "MET" if ok else "MISSED")
PY
