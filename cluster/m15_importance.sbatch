#!/usr/bin/env bash
#SBATCH --job-name=elicitor-m15-importance
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.log
# M15 job (SPEC Q35): how well the agent's model reads importance, on the 12 dev personas of the
# weighted development domain (experiments/m15_phone.toml, tests/data/phone). One GPU (48 GB)
# and one Ollama server that holds one model at a time: llama3.3 70B while the simulator answers
# every question, then qwen3:32b while the LLM updater reads them (values with `update`, levels
# with `update_importance`); the rule updater reads the same answers. The domain has no prompts
# of its own, so every role reads the package's generic prompt. Submit from the repo root:
#   cluster/submit.sh cluster/m15_importance.sbatch [experiment file] [output folder]
# A later attempt (after a prompt revision) goes into a new folder and starts from the first
# attempt's reply cache, so it reads the same answers:
#   cluster/submit.sh cluster/m15_importance.sbatch experiments/m15_phone.toml results/m15_phone_2
set -eo pipefail
export CONFIG="${1:-experiments/m15_phone.toml}"
out="${2:-results/m15_phone}"
first="results/m15_phone"
export AGENT_GPUS=0 AGENT_PARALLEL=4 SHARED_MAX_LOADED=1
source cluster/job_setup.sh
source cluster/serve_models.sh
trap stop_models EXIT

if [[ "$out" != "$first" && ! -f "$out/llm_cache.sqlite" && -f "$first/llm_cache.sqlite" ]]; then
    mkdir -p "$out"
    cp "$first/llm_cache.sqlite" "$out/llm_cache.sqlite"
    echo "reply cache copied from $first"
fi
sha256sum "$CONFIG" tests/data/phone/schema.toml tests/data/phone/personas.jsonl \
    src/elicitor/prompts/update.txt src/elicitor/prompts/update_importance.txt \
    src/elicitor/prompts/simulate.txt src/elicitor/prompts/styles.toml
elicitor make-data tests/data/phone --check

start=$(date +%s)
elicitor calibrate "$CONFIG" --workers 16 --out "$out"
echo "calibration: $(( $(date +%s) - start )) s"
OLLAMA_HOST="${ELICITOR_SERVERS_AGENT#http://}" ollama ps

# The numbers SPEC Q35 asks for, read from calibration.json. M15 sets no bar: exit status 0.
python - "$out/calibration.json" <<'PY'
import json, sys

r = json.load(open(sys.argv[1], encoding="utf-8"))
print(f"{r['answers']} answers, leak rate {r['leak_rate']:.1%}, models {r['models']}")
for reader in ("rule", "llm"):
    rho = r["rho"][reader]
    print(reader, " ".join(f"{k} {v['rho']:.4f} [{v['ci_low']:.3f}, {v['ci_high']:.3f}]"
                           for k, v in rho.items()))
    v = r["volunteered"][reader]
    print(f"{reader} volunteered: read {v['read']} of {v['answers']} ({v['read_rate']}), rho "
          f"{v['rho']} [{v['ci_low']}, {v['ci_high']}]; read where no level: "
          f"{v['read_rate_no_level']} of {v['answers_no_level']}")
for role in ("update", "update_importance"):
    s = r["llm"]["roles"].get(role, {})
    attempts = s.get("attempts", 0)
    rate = s.get("parse_failures", 0) / attempts if attempts else 0.0
    print(f"{role}: {s.get('parse_failures', 0)} parse failures in {attempts} attempts"
          f" ({rate:.2%}), failed calls {s.get('failed_calls', 0)}")
PY
