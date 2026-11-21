#!/usr/bin/env bash
# Run AlphaPROBE under the unified cross-paper setting, job after job, resumable.
#
#   bash scripts/run_unified.sh                 # every job in scripts/unified_jobs.txt
#   bash scripts/run_unified.sh main_csi300_s0  # only these jobs
#   bash scripts/run_unified.sh --list          # print jobs and their state
#
# Data (default: the final AlphaData release):
#   ALPHADATA_VERSION=cn_2026.11  ALPHADATA_EXPORT=qlib-first_close
#   -> QLIB_PATH_CN=$ALPHADATA_ROOT/exports/<version>/<export>
#   DATA_PATH=<qlib dir> DATA_TAG=<name>  use any other Qlib dir instead (e.g. ~/.qlib cn_data for tuning)
#
# Unified setting added to every job: train 2016-01-01..2020-12-31, valid 2021, test 2022..2025,
# 3000 LLM candidates (iteration-level stop, ~75 per iteration), pool 50 / length 40 (config),
# no test-period evaluation during mining, --resume.
#
# Safe to stop at any time (Ctrl+C, shutdown, crash): every finished iteration is checkpointed and
# running the script again continues each unfinished job from its last iteration. A failing job is
# retried MAX_ATTEMPTS times (default 3) per queue run, then skipped so the rest of the queue goes on.
# Each run's records are in its log dir: run_meta.jsonl, curve.jsonl, records/iter_*.jsonl,
# pool_final.json, final_pool_detail.json, checkpoint.pt.
set -u
cd "$(dirname "$0")/.."

PY=.venv/Scripts/python.exe
CONFIG=config/alphaprobe_main.json
JOBS_FILE=${JOBS_FILE:-scripts/unified_jobs.txt}
MAX_ATTEMPTS=${MAX_ATTEMPTS:-3}
BUDGET=${BUDGET:-3000}
COMBINE=${COMBINE:-1}   # 1: also run the paper's dynamic factor integrator on the final pool
export MLFLOW_DISABLE_AGENT_HINT=1 PYTHONUNBUFFERED=1 PYTHONIOENCODING=utf-8

SPLIT="--train_start 2016-01-01 --train_end 2020-12-31 --valid_start 2021-01-01 --valid_end 2021-12-31 --test_start 2022-01-01 --test_end 2025-12-31"

# ---- data ----
if [ -n "${DATA_PATH:-}" ]; then
  [ -n "${DATA_TAG:-}" ] || { echo "DATA_PATH needs DATA_TAG (a short name for this data, used in log dir names)"; exit 1; }
  export ALPHADATA_VERSION="$DATA_TAG" ALPHADATA_EXPORT=""
  export QLIB_PATH_CN="$DATA_PATH"
  TAG="$DATA_TAG"
else
  export ALPHADATA_VERSION=${ALPHADATA_VERSION:-cn_2026.11}
  export ALPHADATA_EXPORT=${ALPHADATA_EXPORT:-qlib-first_close}
  root=${ALPHADATA_ROOT:-$(powershell -NoProfile -Command '[Environment]::GetEnvironmentVariable("ALPHADATA_ROOT","User")' | tr -d '\r')}
  [ -n "$root" ] || { echo "ALPHADATA_ROOT is not set"; exit 1; }
  export ALPHADATA_ROOT="$root"
  export QLIB_PATH_CN="$root/exports/$ALPHADATA_VERSION/$ALPHADATA_EXPORT"
  TAG="$ALPHADATA_VERSION-$ALPHADATA_EXPORT"
fi
TAG="${TAG}-unified"
QLIB_PATH_CN=${QLIB_PATH_CN//\\//}
for d in calendars features instruments; do
  [ -d "$QLIB_PATH_CN/$d" ] || { echo "not a Qlib data dir (missing $d): $QLIB_PATH_CN"; exit 1; }
done
LOG_DIR="logs/unified/$TAG"
mkdir -p "$LOG_DIR"
note() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG_DIR/queue.log"; }

# ---- jobs ----
mapfile -t ALL < <(grep -v '^[[:space:]]*#' "$JOBS_FILE" | grep -v '^[[:space:]]*$')
trim() { sed -E 's/^[[:space:]]+|[[:space:]]+$//g' <<<"$1"; }
job_name() { trim "${1%%|*}"; }

if [ "${1:-}" = "--list" ]; then
  echo "data: $QLIB_PATH_CN  (tag $TAG)"
  for job in "${ALL[@]}"; do
    n=$(job_name "$job")
    if [ -f "$LOG_DIR/$n.done" ]; then s=done; elif [ -f "$LOG_DIR/$n.train.log" ]; then s=started; else s=pending; fi
    printf '  %-24s %s\n' "$n" "$s"
  done
  exit 0
fi
JOBS=()
if [ $# -gt 0 ]; then
  for want in "$@"; do
    found=0
    for job in "${ALL[@]}"; do [ "$(job_name "$job")" = "$want" ] && { JOBS+=("$job"); found=1; }; done
    [ $found = 1 ] || { echo "unknown job: $want (see --list)"; exit 1; }
  done
else
  JOBS=("${ALL[@]}")
fi

# ---- checks before a long queue ----
case "$ALPHADATA_VERSION" in *sample*) note "WARNING: $ALPHADATA_VERSION is a smoke-test sample; results are NOT usable";; esac
verify=/e/yifei/Alphadatacode/AlphaData/.venv/Scripts/alphadata.exe
if [ -z "${DATA_PATH:-}" ] && [ -x "$verify" ]; then
  out=$("$verify" verify "$ALPHADATA_VERSION" 2>&1 | tail -1)
  note "alphadata verify $ALPHADATA_VERSION: $out"
  grep -qi intact <<<"$out" || { note "snapshot not intact - stopping"; exit 1; }
fi
[ -z "$(git status --porcelain --untracked-files=no)" ] || note "WARNING: uncommitted code changes; run_meta records git_dirty=true"

training_running() {
  powershell -NoProfile -Command "@(Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Where-Object { \$_.CommandLine -like '*train_new_work*' }).Count" | tr -d '\r'
}
while [ "$(training_running)" != "0" ]; do note "waiting for a running train_new_work.py to finish"; sleep 600; done

note "queue start: ${#JOBS[@]} job(s), data $QLIB_PATH_CN"
for job in "${JOBS[@]}"; do
  IFS='|' read -r name profile args <<<"$job"
  name=$(trim "$name"); profile=$(trim "$profile"); args=$(trim "$args")
  [ -f "$LOG_DIR/$name.done" ] && { note "skip $name (done)"; continue; }
  if [ -n "$profile" ] && [ ! -f ".env.$profile" ]; then note "FAILED $name: .env.$profile not found"; continue; fi
  instruments=$(sed -E 's/.*--instruments ([^ ]+).*/\1/' <<<"$args")
  seed=$(sed -E 's/.*--seed ([^ ]+).*/\1/' <<<"$args")
  train_log="$LOG_DIR/$name.train.log"

  ok=0
  for attempt in $(seq 1 "$MAX_ATTEMPTS"); do
    note "train $name (attempt $attempt): $args"
    echo "===== $(date '+%F %T') start/resume (attempt $attempt) =====" >> "$train_log"
    # shellcheck disable=SC2086
    if (
      if [ -n "$profile" ]; then set -a; . "./.env.$profile"; set +a; fi
      exec $PY train_new_work.py --config "$CONFIG" $SPLIT --search_time 100 --candidate_budget "$BUDGET" \
        --no-test_eval --log_freq 1000 --resume --run_tag "$TAG" $args
    ) >> "$train_log" 2>&1; then ok=1; break; fi
    note "train $name attempt $attempt failed (see $train_log)"
    sleep 60
  done
  [ $ok = 1 ] || { note "FAILED train $name after $MAX_ATTEMPTS attempts; run the queue again to resume it"; continue; }

  run_dir=$(grep -a '^Log dir: ' "$train_log" | tail -1 | cut -d' ' -f3-)
  pool="$run_dir/pool_final.json"
  [ -f "$pool" ] || { note "FAILED $name: $pool not found"; continue; }

  if [ "$COMBINE" = 1 ]; then
    note "combine $name (paper integrator): $pool"
    # shellcheck disable=SC2086
    if ! $PY run_adaptive_combination.py --config "$CONFIG" $SPLIT --seed "$seed" --instruments "$instruments" \
          --expressions_file "$pool" > "$LOG_DIR/$name.combine.log" 2>&1; then
      note "FAILED combine $name (see $LOG_DIR/$name.combine.log); mining result is kept"; continue
    fi
  fi
  echo "$run_dir" > "$LOG_DIR/$name.done"
  note "done $name -> $run_dir"
done
note "queue finished"
