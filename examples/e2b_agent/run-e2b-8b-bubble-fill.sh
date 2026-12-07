#!/usr/bin/env bash
# Run only the bubble_fill scheduler policy in an isolated Ray session.

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export AB_RUN_ID=e2bsched-10step-split-20261207
export SCHEDULER_POLICY=bubble_fill

exec bash "${SCRIPT_DIR}/run-e2b-8b-scheduler-single.sh"
