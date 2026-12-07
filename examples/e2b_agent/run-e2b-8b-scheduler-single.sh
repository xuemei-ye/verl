#!/usr/bin/env bash
# Common runner for one interaction-scheduler policy on one node with eight NPUs.
# Use run-e2b-8b-static-lane.sh or run-e2b-8b-bubble-fill.sh instead of invoking
# this file directly.

set -euo pipefail

cd /root/work/yexuemei/verl

PYTHON_BIN="${PYTHON_BIN:-/usr/local/python3.11.14/bin/python3}"
export PATH=/usr/local/python3.11.14/bin:${PATH}

source /usr/local/Ascend/cann-8.5.1/set_env.sh

export PYTHONPATH="/root/work/yexuemei/verl:${PYTHONPATH:-}"
export VERL_PLATFORM=huawei
export DEVICE=npu
export VERL_USE_UV=0
export PYTHONUNBUFFERED=1
export PYTHONFAULTHANDLER=1
export VERL_LOGGING_LEVEL=INFO
export MPLBACKEND=Agg
export RAY_USAGE_STATS_ENABLED=0
export RAY_USAGE_STATS_PROMPT_ENABLED=0

# Bound each Ray log file. These variables must be set before `ray start`.
export RAY_ROTATION_MAX_BYTES="${RAY_ROTATION_MAX_BYTES:-104857600}"
export RAY_ROTATION_BACKUP_COUNT="${RAY_ROTATION_BACKUP_COUNT:-2}"

# Keep allocator behavior consistent with the verified training configuration.
unset PYTORCH_NPU_ALLOC_CONF

export E2B_API_URL="${E2B_API_URL:-https://dev-e2b.xiaobei.top}"
export E2B_DOMAIN="${E2B_DOMAIN:-dev-e2b.xiaobei.top}"
export E2B_PROXY="${E2B_PROXY:-http://10.202.9.50:3928}"
: "${E2B_API_KEY:?Please set E2B_API_KEY through the platform Secret or environment}"
export E2B_API_KEY

: "${SCHEDULER_POLICY:?SCHEDULER_POLICY must be static_lane or bubble_fill}"
case "${SCHEDULER_POLICY}" in
  static_lane)
    POLICY_TAG=sl
    ;;
  bubble_fill)
    POLICY_TAG=bf
    ;;
  *)
    echo "Unsupported SCHEDULER_POLICY=${SCHEDULER_POLICY}" >&2
    exit 2
    ;;
esac

MODEL_PATH="${MODEL_PATH:-/root/work/models/Qwen3-8B}"
TRAINER_SCRIPT="${TRAINER_SCRIPT:-examples/gspo_trainer/run_qwen3_8b_fsdp.sh}"
TRAIN_FILE="${TRAIN_FILE:-/root/work/yexuemei/data/e2b-agent-gsm8k-full/train-full-fixed.parquet}"
VAL_FILE="${VAL_FILE:-/root/work/yexuemei/data/e2b-agent-gsm8k-full/test-full-fixed.parquet}"
TOOL_CONFIG="${TOOL_CONFIG:-/root/work/yexuemei/verl/examples/e2b_agent/tool_config.yaml}"

TARGET_STEPS="${TARGET_STEPS:-10}"
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-16}"
PPO_MINI_BATCH_SIZE="${PPO_MINI_BATCH_SIZE:-${TRAIN_BATCH_SIZE}}"
ROLLOUT_N="${ROLLOUT_N:-8}"
AGENT_NUM_WORKERS="${AGENT_NUM_WORKERS:-1}"
MAX_ASSISTANT_TURNS="${MAX_ASSISTANT_TURNS:-2}"
MAX_RESIDENT_TRAJECTORIES="${MAX_RESIDENT_TRAJECTORIES:-32}"
MAX_GENERATION_CONCURRENCY="${MAX_GENERATION_CONCURRENCY:-8}"
MAX_TOOL_CONCURRENCY="${MAX_TOOL_CONCURRENCY:-8}"

# This split runner is intentionally one node with eight NPUs.
TRAIN_NNODES="${TRAIN_NNODES:-1}"
NPU_PER_NODE="${NPU_PER_NODE:-8}"
if [ "${TRAIN_NNODES}" != "1" ]; then
  echo "This runner supports TRAIN_NNODES=1 only; got ${TRAIN_NNODES}" >&2
  exit 2
fi

SP_SIZE="${SP_SIZE:-2}"
ROLLOUT_TP="${ROLLOUT_TP:-2}"
ROLLOUT_GPU_MEM_UTIL="${ROLLOUT_GPU_MEM_UTIL:-0.40}"
MAX_PROMPT_LENGTH="${MAX_PROMPT_LENGTH:-2048}"
MAX_RESPONSE_LENGTH="${MAX_RESPONSE_LENGTH:-1536}"
PPO_MAX_TOKEN_LEN_PER_GPU="${PPO_MAX_TOKEN_LEN_PER_GPU:-3072}"

export RANK="${RANK:-0}"
if [ "${RANK}" != "0" ]; then
  echo "This single-node runner requires RANK=0; got ${RANK}" >&2
  exit 2
fi

RAY_HEAD_ADDRESS="${RAY_HEAD_ADDRESS:-127.0.0.1:6379}"
RAY_CLUSTER_TIMEOUT="${RAY_CLUSTER_TIMEOUT:-1200}"
EXPERIMENT_ROOT="${EXPERIMENT_ROOT:-/root/work/yexuemei/experiments}"
export NPU_PER_NODE RAY_CLUSTER_TIMEOUT

# Set the same AB_RUN_ID for the two independent policy runs so their outputs
# share one comparison directory. If omitted, this run receives its own ID.
AB_RUN_ID="${AB_RUN_ID:-e2bsched-$(date +%Y%m%d-%H%M%S)}"
if ! [[ "${AB_RUN_ID}" =~ ^[a-zA-Z0-9_-]{1,64}$ ]]; then
  echo "Invalid AB_RUN_ID=${AB_RUN_ID}" >&2
  exit 2
fi

AB_ROOT="${EXPERIMENT_ROOT}/e2b-scheduler-split-${AB_RUN_ID}"
RUN_ROOT="${AB_ROOT}/${SCHEDULER_POLICY}"
RESULT_FILE="${RUN_ROOT}/result.env"

# Ray logs and object spilling use different directories on the
# container-local overlay filesystem. This avoids the shared /root/work mount,
# which can remain above Ray's 95% full threshold even with substantial free
# space. Ray's AF_UNIX socket path is limited to 107 bytes, so the local paths
# must remain short; the full run ID is retained only in the shared output path.
# Override RAY_SPILL_ROOT only with another large node-local filesystem.
RAY_TEMP_ROOT="${RAY_TEMP_ROOT:-/tmp/r}"
RAY_SPILL_ROOT="${RAY_SPILL_ROOT:-/tmp/rs}"
RAY_TEMP_DIR="${RAY_TEMP_ROOT}/${POLICY_TAG}"
RAY_SPILL_DIR="${RAY_SPILL_ROOT}/${POLICY_TAG}"
MIN_RAY_FREE_GB="${MIN_RAY_FREE_GB:-200}"
KEEP_RAY_TEMP="${KEEP_RAY_TEMP:-0}"

mkdir -p \
  "${AB_ROOT}/logs" \
  "${RUN_ROOT}/rollouts" \
  "${RUN_ROOT}/checkpoints" \
  "${RAY_TEMP_ROOT}" \
  "${RAY_SPILL_ROOT}"

if [ "${#RAY_TEMP_DIR}" -gt 32 ]; then
  echo "RAY_TEMP_DIR is too long for Ray AF_UNIX sockets: ${RAY_TEMP_DIR}" >&2
  echo "Use a shorter RAY_TEMP_ROOT, for example /tmp/r" >&2
  exit 2
fi

if [ -e "${RESULT_FILE}" ]; then
  echo "Policy result already exists: ${RESULT_FILE}" >&2
  echo "Use a new AB_RUN_ID for another run." >&2
  exit 2
fi

echo "===== Install runtime dependencies ====="
bash /root/work/yexuemei/verl/jiutian-env/install-verl-runtim.sh
bash /root/work/yexuemei/verl/jiutian-env/install_e2b_matplotlib_offline.sh

check_free_space() {
  local path=$1
  local label=$2
  local available_kb
  local required_kb

  available_kb="$(df -Pk "${path}" | awk 'NR == 2 {print $4}')"
  required_kb=$((MIN_RAY_FREE_GB * 1024 * 1024))

  echo "${label}: path=${path} available_gb=$((available_kb / 1024 / 1024))"
  df -hT "${path}"
  df -ih "${path}"

  if [ "${available_kb}" -lt "${required_kb}" ]; then
    echo "${label} has less than ${MIN_RAY_FREE_GB} GiB free space" >&2
    exit 3
  fi
}

echo "===== Ray storage preflight ====="
check_free_space "${RAY_TEMP_ROOT}" "Ray session filesystem"
check_free_space "${RAY_SPILL_ROOT}" "Ray spill filesystem"

TEMP_DEVICE="$(df -P "${RAY_TEMP_ROOT}" | awk 'NR == 2 {print $1}')"
SPILL_DEVICE="$(df -P "${RAY_SPILL_ROOT}" | awk 'NR == 2 {print $1}')"
if [ "${TEMP_DEVICE}" = "${SPILL_DEVICE}" ]; then
  echo "INFO: Ray session and spill use separate directories on local filesystem: ${TEMP_DEVICE}"
  echo "Per-run cleanup and the free-space guard remain enabled."
fi

RAYSTART_LOG="${AB_ROOT}/logs/raystart-${SCHEDULER_POLICY}.launcher.log"
RAYSTOP_LOG="${AB_ROOT}/logs/raystop-${SCHEDULER_POLICY}.log"

cleanup_ray_dir() {
  local path=$1
  local parent=$2

  case "${path}" in
    "${parent}"/*)
      rm -rf -- "${path}"
      ;;
    *)
      echo "Refusing to clean unexpected Ray path: ${path}" >&2
      ;;
  esac
}

cleanup() {
  local exit_code=$?
  trap - EXIT INT TERM
  set +e

  ray stop --force >> "${RAYSTOP_LOG}" 2>&1

  if [ "${KEEP_RAY_TEMP}" != "1" ]; then
    cleanup_ray_dir "${RAY_TEMP_DIR}" "${RAY_TEMP_ROOT}"
    cleanup_ray_dir "${RAY_SPILL_DIR}" "${RAY_SPILL_ROOT}"
  else
    echo "KEEP_RAY_TEMP=1; preserved ${RAY_TEMP_DIR} and ${RAY_SPILL_DIR}" \
      >> "${RAYSTOP_LOG}"
  fi

  exit "${exit_code}"
}
trap cleanup EXIT

echo "===== Stop stale local Ray processes ====="
ray stop --force > "${RAYSTOP_LOG}" 2>&1 || true

# Only remove the uniquely named directories for this policy run. Never remove
# the roots or another experiment's Ray data.
cleanup_ray_dir "${RAY_TEMP_DIR}" "${RAY_TEMP_ROOT}"
cleanup_ray_dir "${RAY_SPILL_DIR}" "${RAY_SPILL_ROOT}"
mkdir -p "${RAY_TEMP_DIR}" "${RAY_SPILL_DIR}"

echo "===== Start isolated Ray head ====="
if ! ray start \
  --head \
  --port=6379 \
  --temp-dir="${RAY_TEMP_DIR}" \
  --object-spilling-directory="${RAY_SPILL_DIR}" \
  --dashboard-host=0.0.0.0 \
  > "${RAYSTART_LOG}" 2>&1; then
  echo "Ray start failed; launcher log follows:" >&2
  cat "${RAYSTART_LOG}" >&2
  exit 4
fi

export RAY_ADDRESS="${RAY_HEAD_ADDRESS}"

echo "===== Wait for one-node Ray cluster ====="
"${PYTHON_BIN}" - <<'PY' 2>&1 | tee "${AB_ROOT}/logs/ray-cluster-check-${SCHEDULER_POLICY}.log"
import os
import time

import ray


address = os.environ["RAY_ADDRESS"]
expected_npu = float(os.environ["NPU_PER_NODE"])
timeout = float(os.environ["RAY_CLUSTER_TIMEOUT"])
deadline = time.monotonic() + timeout
last_error = None

while time.monotonic() < deadline:
    try:
        if not ray.is_initialized():
            ray.init(address=address, logging_level="WARNING")

        alive = [node for node in ray.nodes() if node.get("Alive")]
        topology = {
            node.get("NodeManagerAddress"): node.get("Resources", {}).get("NPU", 0)
            for node in alive
        }
        print(f"Ray topology: {topology}", flush=True)

        if len(topology) == 1 and all(value == expected_npu for value in topology.values()):
            print(f"RAY_CLUSTER_READY address={address} topology={topology}", flush=True)
            ray.shutdown()
            break

        last_error = f"expected one node x {expected_npu:g} NPU, got {topology}"
    except Exception as exc:
        last_error = repr(exc)
        if ray.is_initialized():
            ray.shutdown()

    time.sleep(5)
else:
    raise TimeoutError(f"Ray cluster was not ready within {timeout:g}s: {last_error}")
PY

test -f "${MODEL_PATH}/config.json"
test -f "${TRAINER_SCRIPT}"
test -f "${TRAIN_FILE}"
test -f "${VAL_FILE}"
test -f "${TOOL_CONFIG}"

cat <<EOF | tee "${RUN_ROOT}/config.txt"
AB_RUN_ID=${AB_RUN_ID}
SCHEDULER_POLICY=${SCHEDULER_POLICY}
MODEL_PATH=${MODEL_PATH}
TRAINER_SCRIPT=${TRAINER_SCRIPT}
TRAIN_NNODES=${TRAIN_NNODES}
NPU_PER_NODE=${NPU_PER_NODE}
TARGET_STEPS=${TARGET_STEPS}
TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE}
PPO_MINI_BATCH_SIZE=${PPO_MINI_BATCH_SIZE}
ROLLOUT_N=${ROLLOUT_N}
SP_SIZE=${SP_SIZE}
ROLLOUT_TP=${ROLLOUT_TP}
ROLLOUT_GPU_MEM_UTIL=${ROLLOUT_GPU_MEM_UTIL}
AGENT_NUM_WORKERS=${AGENT_NUM_WORKERS}
MAX_ASSISTANT_TURNS=${MAX_ASSISTANT_TURNS}
MAX_RESIDENT_TRAJECTORIES=${MAX_RESIDENT_TRAJECTORIES}
MAX_GENERATION_CONCURRENCY=${MAX_GENERATION_CONCURRENCY}
MAX_TOOL_CONCURRENCY=${MAX_TOOL_CONCURRENCY}
RAY_ADDRESS=${RAY_ADDRESS}
RAY_TEMP_DIR=${RAY_TEMP_DIR}
RAY_SPILL_DIR=${RAY_SPILL_DIR}
RAY_ROTATION_MAX_BYTES=${RAY_ROTATION_MAX_BYTES}
RAY_ROTATION_BACKUP_COUNT=${RAY_ROTATION_BACKUP_COUNT}
VERL_GIT_COMMIT=$(git rev-parse HEAD)
EOF

echo "===== E2B preflight ====="
"${PYTHON_BIN}" \
  -m verl.tools.e2b_preflight \
  --tool-config "${TOOL_CONFIG}" \
  2>&1 | tee "${RUN_ROOT}/e2b-preflight.log"

echo "===== Run policy=${SCHEDULER_POLICY} ====="
POLICY_START_EPOCH="$(date +%s.%N)"

set +e
(
  NNODES="${TRAIN_NNODES}" \
  NPUS_PER_NODE="${NPU_PER_NODE}" \
  NDEVICES_PER_NODE="${NPU_PER_NODE}" \
  MODEL_PATH="${MODEL_PATH}" \
  TRAIN_FILE="${TRAIN_FILE}" \
  TEST_FILE="${VAL_FILE}" \
  TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE}" \
  PPO_MINI_BATCH_SIZE="${PPO_MINI_BATCH_SIZE}" \
  ROLLOUT_N="${ROLLOUT_N}" \
  SP_SIZE="${SP_SIZE}" \
  ROLLOUT_TP="${ROLLOUT_TP}" \
  ROLLOUT_GPU_MEM_UTIL="${ROLLOUT_GPU_MEM_UTIL}" \
  MAX_PROMPT_LENGTH="${MAX_PROMPT_LENGTH}" \
  MAX_RESPONSE_LENGTH="${MAX_RESPONSE_LENGTH}" \
  PPO_MAX_TOKEN_LEN_PER_GPU="${PPO_MAX_TOKEN_LEN_PER_GPU}" \
  TOTAL_EPOCHS=1 \
  SAVE_FREQ=-1 \
  TEST_FREQ=-1 \
  PROJECT_NAME=E2B-SCHEDULER-AB \
  EXPERIMENT_NAME="Qwen3-8B-${SCHEDULER_POLICY}" \
  bash "${TRAINER_SCRIPT}" \
    data.train_files="${TRAIN_FILE}" \
    data.val_files="${VAL_FILE}" \
    data.return_raw_chat=True \
    trainer.logger='["console"]' \
    trainer.device=npu \
    trainer.total_training_steps="${TARGET_STEPS}" \
    trainer.val_before_train=False \
    trainer.val_only=False \
    trainer.test_freq=-1 \
    trainer.save_freq=-1 \
    trainer.rollout_data_dir="${RUN_ROOT}/rollouts" \
    trainer.default_local_dir="${RUN_ROOT}/checkpoints" \
    actor_rollout_ref.rollout.mode=async \
    actor_rollout_ref.rollout.n="${ROLLOUT_N}" \
    actor_rollout_ref.rollout.gpu_memory_utilization="${ROLLOUT_GPU_MEM_UTIL}" \
    actor_rollout_ref.rollout.enforce_eager=True \
    actor_rollout_ref.rollout.multi_turn.enable=True \
    actor_rollout_ref.rollout.multi_turn.format=hermes \
    actor_rollout_ref.rollout.multi_turn.tool_config_path="${TOOL_CONFIG}" \
    actor_rollout_ref.rollout.multi_turn.max_parallel_calls=1 \
    actor_rollout_ref.rollout.multi_turn.max_assistant_turns="${MAX_ASSISTANT_TURNS}" \
    actor_rollout_ref.rollout.multi_turn.max_tool_response_length=2048 \
    actor_rollout_ref.rollout.agent.default_agent_loop=tool_agent \
    actor_rollout_ref.rollout.agent.num_workers="${AGENT_NUM_WORKERS}" \
    actor_rollout_ref.rollout.interaction_scheduler.policy="${SCHEDULER_POLICY}" \
    actor_rollout_ref.rollout.interaction_scheduler.max_resident_trajectories="${MAX_RESIDENT_TRAJECTORIES}" \
    actor_rollout_ref.rollout.interaction_scheduler.max_generation_concurrency="${MAX_GENERATION_CONCURRENCY}" \
    actor_rollout_ref.rollout.interaction_scheduler.max_tool_concurrency="${MAX_TOOL_CONCURRENCY}" \
    actor_rollout_ref.actor.use_torch_compile=False \
    actor_rollout_ref.actor.fsdp_config.use_torch_compile=False \
    +ray_kwargs.ray_init.address="${RAY_ADDRESS}" \
    +ray_kwargs.ray_init.runtime_env.env_vars.VERL_LOGGING_LEVEL=INFO
) 2>&1 | tee "${RUN_ROOT}/train.log"
TRAIN_RC=${PIPESTATUS[0]}
set -e

POLICY_WALL_TIME="$({
  awk \
    -v s="${POLICY_START_EPOCH}" \
    -v e="$(date +%s.%N)" \
    'BEGIN {printf "%.1f", e - s}'
})"

echo "EXPERIMENT_WALL_TIME_SECONDS=${POLICY_WALL_TIME}" \
  | tee -a "${RUN_ROOT}/train.log"

cat > "${RESULT_FILE}.tmp" <<EOF
POLICY=${SCHEDULER_POLICY}
TRAIN_EXIT_CODE=${TRAIN_RC}
EXPERIMENT_WALL_TIME_SECONDS=${POLICY_WALL_TIME}
RUN_ROOT=${RUN_ROOT}
EOF
mv -f "${RESULT_FILE}.tmp" "${RESULT_FILE}"

STATIC_LOG="${AB_ROOT}/static_lane/train.log"
BUBBLE_LOG="${AB_ROOT}/bubble_fill/train.log"
if [ -f "${STATIC_LOG}" ] && [ -f "${BUBBLE_LOG}" ]; then
  echo "===== Scheduler A/B comparison ====="
  "${PYTHON_BIN}" \
    examples/e2b_agent/compare_scheduler_runs.py \
    "static_lane=${STATIC_LOG}" \
    "bubble_fill=${BUBBLE_LOG}" \
    | tee "${AB_ROOT}/comparison.md"
fi

echo "POLICY=${SCHEDULER_POLICY}"
echo "TRAIN_EXIT_CODE=${TRAIN_RC}"
echo "RUN_ROOT=${RUN_ROOT}"
echo "AB_ROOT=${AB_ROOT}"

exit "${TRAIN_RC}"
