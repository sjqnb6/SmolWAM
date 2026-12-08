#!/bin/bash
# eval.sh - evaluation entry point for the VLA project
#
# How it works: the task list is split into NUM_WORKERS shards (round-robin).
# Each shard is evaluated sequentially by one independent subprocess running
# eval_vla_bridge.py (cwd = RoboTwin root, so RoboTwin's internal relative
# paths resolve correctly).
# Finally the per-worker result JSONs are aggregated.
#
# Usage:
#   conda activate RoboTwin          # or: PYTHON=/path/to/python bash eval.sh
#   bash eval.sh
#
# Logs:    eval_result/logs/worker_<i>.log
# Results: eval_result/bridge_results/worker_<i>.json and result.txt in each
#          task's output directory
set -u

VLA_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROBOTWIN_ROOT="${ROBOTWIN_ROOT:-$VLA_ROOT/../RoboTwin}"
BRIDGE_SCRIPT="$VLA_ROOT/eval_vla_bridge.py"
PYTHON="${PYTHON:-python}"

# ===== Eval config =====
CKPT_SETTING="${CKPT_SETTING:-sft_2026-07-25_22-40-05}"
CHECKPOINT_EP="${CHECKPOINT_EP:-4}"
TASK_CONFIG="${TASK_CONFIG:-demo_clean}"   # demo_clean / demo_randomized
INSTRUCTION_TYPE="unseen"           # unseen / seen
NORM_STATS_PATH="${NORM_STATS_PATH:-utils/stat-500-all.json}"
SEED=0
TEST_NUM="${TEST_NUM:-5}"
NUM_WORKERS="${NUM_WORKERS:-2}"             # each worker holds its own GPU memory
if [ -n "${GPU_IDS:-}" ]; then
    if [[ ! "$GPU_IDS" =~ ^[0-9]+(,[0-9]+)*$ ]]; then
        echo "GPU_IDS must be a comma-separated list of CUDA GPU indices, such as 0,1" >&2
        exit 1
    fi
    IFS=, read -r -a worker_gpus <<< "$GPU_IDS"
    if [ "${#worker_gpus[@]}" -ne "$NUM_WORKERS" ]; then
        echo "GPU_IDS must contain one GPU index per worker (NUM_WORKERS=$NUM_WORKERS)" >&2
        exit 1
    fi
fi

if [ -n "${CHECKPOINT_PATH:-}" ]; then
    bridge_args=(--checkpoint_path "$CHECKPOINT_PATH")
else
    bridge_args=(--ckpt_setting "$CKPT_SETTING" --checkpoint_ep "$CHECKPOINT_EP")
fi
if [ -n "${CONFIG_PATH:-}" ]; then
    bridge_args+=(--config_path "$CONFIG_PATH")
fi
if [ -n "${TASK_COND_DIR:-}" ]; then
    bridge_args+=(--task_cond_dir "$TASK_COND_DIR")
fi
if [ "${DISABLE_RT_DENOISER:-0}" = 1 ]; then
    bridge_args+=(--disable_rt_denoiser)
fi
if [ -n "${VIDEO_FPS:-}" ]; then
    bridge_args+=(--video_fps "$VIDEO_FPS")
fi

# ===== Task list (commented-out tasks are skipped) =====
TASKS=(
    adjust_bottle
    beat_block_hammer
    blocks_ranking_rgb
    blocks_ranking_size
    click_alarmclock

    click_bell
    dump_bin_bigbin
    grab_roller
    handover_block
    handover_mic

    hanging_mug
    lift_pot

    move_can_pot
    move_pillbottle_pad
    move_playingcard_away
    move_stapler_pad
    open_laptop

    open_microwave
    pick_diverse_bottles
    pick_dual_bottles
    place_a2b_left
    place_a2b_right

    place_bread_basket
    place_bread_skillet
    place_burger_fries

    place_can_basket
    place_cans_plasticbox
    place_container_plate
    place_dual_shoes
    place_empty_cup

    place_fan
    place_mouse_pad
    place_object_basket
    place_object_scale
    place_object_stand

    place_phone_stand
    place_shoe
    press_stapler
    put_bottles_dustbin
    turn_switch

    put_object_cabinet

    rotate_qrcode
    scan_object
    shake_bottle
    shake_bottle_horizontally
    stack_blocks_three

    stack_blocks_two
    stack_bowls_three
    stack_bowls_two
    stamp_seal
)

SAVE_ROOT="$VLA_ROOT/eval_result"
LOG_DIR="$SAVE_ROOT/logs"
RESULT_DIR="$SAVE_ROOT/bridge_results"
mkdir -p "$LOG_DIR" "$RESULT_DIR"
rm -f "$RESULT_DIR"/worker_*.json "$RESULT_DIR"/*_status.json

if [ ${#TASKS[@]} -eq 0 ]; then
    echo "TASKS is empty, uncomment at least one task in this script"
    exit 1
fi

VIDEO_QUOTA_DIR="$(mktemp -d -t lilawam-video-quota-XXXXXXXX)" || exit 1

# ===== Round-robin sharding and parallel launch =====
pids=()
worker_ids=()
for ((w = 0; w < NUM_WORKERS; w++)); do
    chunk=()
    for ((i = w; i < ${#TASKS[@]}; i += NUM_WORKERS)); do
        chunk+=("${TASKS[i]}")
    done
    [ ${#chunk[@]} -eq 0 ] && continue

    echo "[worker $w] tasks: ${chunk[*]}"
    (
        set -o pipefail
        : > "$LOG_DIR/worker_$w.log"
        if [ -n "${GPU_IDS:-}" ]; then
            export CUDA_VISIBLE_DEVICES="${worker_gpus[w]}"
            echo "[worker $w] CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES" >> "$LOG_DIR/worker_$w.log"
        fi
        ROBOTWIN_ROOT="$ROBOTWIN_ROOT" "$PYTHON" -u "$BRIDGE_SCRIPT" \
            --task_names "${chunk[@]}" \
            --task_config "$TASK_CONFIG" \
            --instruction_type "$INSTRUCTION_TYPE" \
            "${bridge_args[@]}" \
            --norm_stats_path "$NORM_STATS_PATH" \
            --vla_root "$VLA_ROOT" \
            --save_root "$SAVE_ROOT" \
            --result_json "$RESULT_DIR/worker_$w.json" \
            --video_quota_dir "$VIDEO_QUOTA_DIR" \
            --seed "$SEED" \
            --test_num "$TEST_NUM" 2>&1 |
            tee -a "$LOG_DIR/worker_$w.log" |
            sed -un "s/^\\[Progress\\] /[worker $w] /p"
    ) &
    pids+=($!)
    worker_ids+=($w)
done

# ===== Wait for all workers =====
fail=0
for idx in "${!pids[@]}"; do
    if ! wait "${pids[$idx]}"; then
        echo "\033[91m[worker ${worker_ids[$idx]}] exited abnormally, check $LOG_DIR/worker_${worker_ids[$idx]}.log\033[0m"
        fail=1
    fi
done

rm -rf -- "$VIDEO_QUOTA_DIR"

# ===== Aggregate results from all workers =====
"$PYTHON" - "$RESULT_DIR" <<'EOF'
import glob, json, os, sys

files = sorted(fp for fp in glob.glob(os.path.join(sys.argv[1], "worker_*.json"))
               if not fp.endswith("_status.json"))
results = []
for fp in files:
    with open(fp) as f:
        results.extend(json.load(f)["results"])

print("\n" + "=" * 50)
total_suc, total_tests = 0, 0
for r in results:
    total_suc += r["success"]
    total_tests += r["test_num"]
    print(f" - {r['task_name']}: {r['success']}/{r['test_num']} ({r['success_rate']*100:.1f}%)")

if total_tests > 0:
    print(f"\n>>> Avg Success Rate: {total_suc}/{total_tests} "
          f"({total_suc/total_tests*100:.2f}%) <<<")
else:
    print("No task produced results, check the worker logs")
print("=" * 50 + "\n")
EOF

[ $fail -ne 0 ] && echo "WARNING: some workers exited abnormally, the summary above may be incomplete (logs in $LOG_DIR)"
exit 0
