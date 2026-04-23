#!/usr/bin/env bash
# =============================================================================
# run_parallel_batch.sh
#
# Launches batch_train_predict.py in parallel using station sharding.
# All shards run concurrently; the script waits for every one to finish,
# then merges the per-shard JSON reports into a single summary.
#
# Usage:
#   ./run_parallel_batch.sh [options]
#
# Options (all optional):
#   --start-date DATE      Training data start date (default: 2022-01-01)
#   --end-date   DATE      Training data end date   (default: 2025-04-30)
#   --shards     N         Number of parallel workers (default: 4)
#   --log-dir    DIR       Where to write logs (default: logs)
#   --retries    N         Per-station retries (default: 1)
#   --extra      "..."     Extra flags passed verbatim to batch_train_predict.py
#
# Example:
#   ./run_parallel_batch.sh --shards 4 --start-date 2022-01-01 --end-date 2025-04-30
#   ./run_parallel_batch.sh --shards 8 --extra "--resume-skip-existing --retries 2"
# =============================================================================
set -euo pipefail

# ---------- defaults ---------------------------------------------------------
START_DATE="2022-01-01"
END_DATE="2025-04-30"
SHARDS=4
LOG_DIR="logs"
RETRIES=1
EXTRA_FLAGS=""
RUN_PREFLIGHT=false

# ---------- argument parsing -------------------------------------------------
while [[ $# -gt 0 ]]; do
    case "$1" in
        --start-date) START_DATE="$2"; shift 2 ;;
        --end-date)   END_DATE="$2";   shift 2 ;;
        --shards)     SHARDS="$2";     shift 2 ;;
        --log-dir)    LOG_DIR="$2";    shift 2 ;;
        --retries)    RETRIES="$2";    shift 2 ;;
        --extra)      EXTRA_FLAGS="$2"; shift 2 ;;
        --preflight)  RUN_PREFLIGHT=true; shift ;;
        *) echo "Unknown option: $1" >&2; exit 1 ;;
    esac
done

# ---------- setup ------------------------------------------------------------
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$SCRIPT_DIR"

if [[ ! -f "${REPO_ROOT}/src/batch_train_predict.py" ]]; then
    echo "Cannot find ${REPO_ROOT}/src/batch_train_predict.py. Run this script from the repo root copy." >&2
    exit 1
fi

if [[ ! -f "${REPO_ROOT}/src/merge_batch_reports.py" ]]; then
    echo "Cannot find ${REPO_ROOT}/src/merge_batch_reports.py. Expected helper script is missing." >&2
    exit 1
fi

# Anchor relative log directory to repo root.
if [[ "${LOG_DIR}" != /* ]]; then
    LOG_DIR="${REPO_ROOT}/${LOG_DIR}"
fi

RUN_TS=$(date +"%Y%m%d_%H%M%S")
REPORTS_DIR="${LOG_DIR}/parallel_${RUN_TS}"
MERGED_REPORT="${LOG_DIR}/merged_report_${RUN_TS}.json"

mkdir -p "${REPORTS_DIR}"

# Activate venv if present and not already active
if [[ -z "${VIRTUAL_ENV:-}" && -f "${REPO_ROOT}/.venv/bin/activate" ]]; then
    # shellcheck disable=SC1091
    source "${REPO_ROOT}/.venv/bin/activate"
fi

echo "======================================================================"
echo "  Parallel batch train/predict"
echo "  Date range : ${START_DATE} -> ${END_DATE}"
echo "  Shards     : ${SHARDS}"
echo "  Reports    : ${REPORTS_DIR}"
echo "  Live logs  : tail -f ${REPORTS_DIR}/shard_*_stdout.log"
echo "  MLflow     : enabled by default (add --no-log-to-mlflow in --extra to disable)"
echo "======================================================================"

# ---------- optional preflight scan (single-process, before shards) ----------
if ${RUN_PREFLIGHT}; then
    PREFLIGHT_REPORT="${REPORTS_DIR}/preflight.csv"
    echo ""
    echo "Running preflight scan (this may take a few minutes)..."
    # shellcheck disable=SC2086
    python "${REPO_ROOT}/src/batch_train_predict.py" \
        --start-date "${START_DATE}" \
        --end-date   "${END_DATE}" \
        --preflight \
        --preflight-report "${PREFLIGHT_REPORT}" \
        --log-dir    "${LOG_DIR}" \
        ${EXTRA_FLAGS}
    echo "Preflight report written to: ${PREFLIGHT_REPORT}"
    echo ""
fi

# ---------- launch shards in background --------------------------------------
PIDS=()
SHARD_REPORTS=()

cleanup_children() {
    echo ""
    echo "Signal received, forwarding termination to shard processes..."
    for pid in "${PIDS[@]:-}"; do
        if [[ -n "${pid}" ]] && kill -0 "${pid}" 2>/dev/null; then
            kill -TERM "${pid}" 2>/dev/null || true
        fi
    done
    # Give children a brief chance to exit gracefully.
    for pid in "${PIDS[@]:-}"; do
        if [[ -n "${pid}" ]]; then
            wait "${pid}" 2>/dev/null || true
        fi
    done
    echo "Stopped all running shards."
    exit 130
}

trap cleanup_children INT TERM

for (( i=0; i<SHARDS; i++ )); do
    REPORT="${REPORTS_DIR}/shard_${i}.json"
    SHARD_REPORTS+=("${REPORT}")

    echo "Starting shard ${i}/${SHARDS}..."
    # shellcheck disable=SC2086
    python "${REPO_ROOT}/src/batch_train_predict.py" \
        --start-date  "${START_DATE}" \
        --end-date    "${END_DATE}" \
        --shard-index "${i}" \
        --shard-count "${SHARDS}" \
        --retries     "${RETRIES}" \
        --failed-report "${REPORTS_DIR}/shard_${i}_failed.csv" \
        --json-report "${REPORT}" \
        --log-dir     "${LOG_DIR}" \
        ${EXTRA_FLAGS} \
        >"${REPORTS_DIR}/shard_${i}_stdout.log" 2>&1 &
    PIDS+=($!)
done

# ---------- wait + collect exit codes ----------------------------------------
ALL_OK=true
DONE=()
for (( i=0; i<SHARDS; i++ )); do
    DONE+=(0)
done

while :; do
    running=0
    for (( i=0; i<SHARDS; i++ )); do
        pid="${PIDS[$i]}"
        if [[ "${DONE[$i]}" -eq 1 ]]; then
            continue
        fi
        if kill -0 "${pid}" 2>/dev/null; then
            running=$((running + 1))
        else
            if wait "${pid}"; then
                echo "Shard ${i} finished OK (PID ${pid})"
            else
                echo "Shard ${i} FAILED (PID ${pid}, exit $?)" >&2
                ALL_OK=false
            fi
            DONE[$i]=1
        fi
    done

    if [[ "${running}" -eq 0 ]]; then
        break
    fi

    now="$(date +"%H:%M:%S")"
    echo "[${now}] Waiting... ${running}/${SHARDS} shards still running"
    for (( i=0; i<SHARDS; i++ )); do
        log_file="${REPORTS_DIR}/shard_${i}_stdout.log"
        if [[ -f "${log_file}" ]]; then
            last_line="$(tail -n 1 "${log_file}" 2>/dev/null || true)"
            if [[ -n "${last_line}" ]]; then
                echo "  shard ${i}: ${last_line}"
            fi
        fi
    done
    sleep 20
done

# ---------- merge reports ----------------------------------------------------
echo ""
echo "Merging ${SHARDS} shard reports..."
python "${REPO_ROOT}/src/merge_batch_reports.py" \
    "${SHARD_REPORTS[@]}" \
    --output "${MERGED_REPORT}"

echo ""
echo "Merged report: ${MERGED_REPORT}"

# ---------- exit code --------------------------------------------------------
if ${ALL_OK}; then
    echo "All shards completed successfully."
    exit 0
else
    echo "One or more shards reported failures. Check ${REPORTS_DIR}/ for details." >&2
    exit 1
fi
