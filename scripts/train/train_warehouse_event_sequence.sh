#!/usr/bin/env bash
# Run from any directory with the MPD Python environment activated.
set -eo pipefail
cd "$(dirname "$0")/../.."
source set_env_variables.sh
mkdir -p logs
exec 9>logs/.warehouse-event-sequence.lock
flock -n 9 || { echo 'A Warehouse training sequence is already running.' >&2; exit 1; }

run_stage() {
    local stage=$1 target=$2 data=$3 output=$4
    shift 4
    local module="scripts.train.train_warehouse_event_${stage}" step=0
    local process_pattern="^[^ ]*python[^ ]* .*scripts[./]train[./]train_warehouse_event_${stage}([.]py)?([[:space:]]|$)"
    local -a init=()
    if pgrep -f "$process_pattern" >/dev/null; then
        echo "Waiting for the active $stage trainer."
        while pgrep -f "$process_pattern" >/dev/null; do sleep 30; done
    fi
    if [[ -f "$output/last.pt" ]]; then
        step=$(python -c 'import sys,torch; print(torch.load(sys.argv[1], map_location="cpu", weights_only=False)["step"])' "$output/last.pt")
        init=(--resume)
    elif [[ "$stage" == jd ]]; then
        init=(--spatial-checkpoint logs/warehouse-event-static/last.pt)
    fi
    if (( step < target )); then
        python -u -m "$module" --device cuda:0 --dataset "$data" --output "$output" \
            --max-steps "$target" "${init[@]}" "$@"
    else
        echo "$stage already reached step $step."
    fi
}

run_stage static 3000000 logs/warehouse-event-data/v1 logs/warehouse-event-static \
    --checkpoint-every 50000 --archive-checkpoints
run_stage jd 500000 logs/warehouse-event-data/v2 logs/warehouse-event-jd \
    --checkpoint-every 5000 --archive-checkpoints
run_stage static_tangent 3000000 logs/warehouse-event-data/v1 logs/warehouse-event-static-tangent \
    --checkpoint-every 50000 --archive-checkpoints
