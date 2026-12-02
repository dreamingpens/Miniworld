#!/bin/sh
set -eu

# Static-scene counterpart to multi-agent-with-cctv-dataset.sh. Every visible
# object remains fixed; only the four agents translate or rotate.
NUM_WORKERS="${NUM_WORKERS:-12}"
OUTPUT_ROOT="${OUTPUT_ROOT:-./out/multi_512_static_dataset_validated_10k}"
BLOCK_SIZE="${BLOCK_SIZE:-100}"
PYTHON_BIN="${PYTHON_BIN:-.venv/bin/python}"

generate_split() (
    split_name="$1"
    num_videos="$2"
    base_seed="$3"

    "${PYTHON_BIN}" -m scripts.generate_videos_batch \
        --env-name MiniWorld-MovingBlockWorld-v0 \
        --dataset-root "${OUTPUT_ROOT}/${split_name}" \
        --num-videos "${num_videos}" \
        --block-size "${BLOCK_SIZE}" \
        --num-processes "${NUM_WORKERS}" \
        --item-directories \
        --seed "${base_seed}" \
        -- \
        --num-agents 4 \
        --agent-mesh agent_robot \
        --turn-step-deg 90 \
        --forward-step 1.0 \
        --heading-zero \
        --blocks-static \
        --no-time-limit \
        --render-width 512 \
        --render-height 512 \
        --obs-width 64 \
        --obs-height 64 \
        --steps 120 \
        --room-size 16 \
        --block-size-xy 0.7 \
        --block-height 1.5 \
        --agent-box-allow-overlap \
        --box-allow-overlap \
        --policy biased_walk_v2 \
        --forward-prob 0.90 \
        --cam-fov-y 60 \
        --num-blocks-min 6 \
        --num-blocks-max 10 \
        --ensure-base-palette \
        --randomize-wall-tex \
        --randomize-floor-tex \
        --randomize-box-tex \
        --box-and-ball \
        --num-static-objects 12 \
        --static-object-spacing 3.0 \
        --four-corner-cameras \
        --camera-streams-only \
        --output-2d-map-frame
)

generate_split train 10000 6123
generate_split validation 1000 16123

"${PYTHON_BIN}" scripts/validate_agent_bounds.py "${OUTPUT_ROOT}" \
    --report-dir "${OUTPUT_ROOT}/validation_reports" \
    --fail-on-invalid

"${PYTHON_BIN}" scripts/build_static_dataset_metadata.py "${OUTPUT_ROOT}" \
    --expected-train 10000 \
    --expected-validation 1000
