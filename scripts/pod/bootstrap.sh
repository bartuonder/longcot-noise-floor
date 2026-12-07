#!/bin/sh
# Usage (from the repository root on the pod): bootstrap.sh JOB.yaml VOLUME
# Builds the locked environments and hands over to the supervisor.
# ENVIRONMENTS must include train: the supervisor and telemetry run from it.
set -eu

job=$1
volume=$2

# Pod variables live on PID 1; SSH sessions do not inherit them.
for name in RUNPOD_POD_ID RUNPOD_API_KEY HF_TOKEN WANDB_API_KEY IMAGE_DIGEST \
    POD_PRICE_PER_HOUR RUNPOD_DC_ID RESULTS_REPO; do
    value=$(tr '\0' '\n' < /proc/1/environ | sed -n "s/^$name=//p")
    [ -n "$value" ] && export "$name=$value"
done
export HF_HOME="$volume/hf" PYTHONUNBUFFERED=1

# A failure must not leave an idle pod behind, and must not lose anything: keep the
# log on the volume disk and stop (never delete) the pod.
trap 'status=$?; [ "$status" -eq 0 ] || { sleep 600; cp /root/bootstrap.log "$volume/";
    runpodctl stop pod "$RUNPOD_POD_ID" || runpodctl pod stop "$RUNPOD_POD_ID"; }' EXIT

pip install --quiet --break-system-packages uv==0.13.7
export ENVIRONMENTS="${ENVIRONMENTS:-train vllm}"
sh docker/install_envs.sh . /opt/venvs

# Job files are named after their run id.
run="$volume/runs/$(basename "$job" .yaml)"
mkdir -p "$run"
nohup /opt/venvs/train/bin/python -m scripts.pod.telemetry --out "$run/gpu_log.csv" \
    > /root/telemetry.log 2>&1 &

/opt/venvs/train/bin/python -m scripts.pod.supervisor "$job" --volume "$volume"
