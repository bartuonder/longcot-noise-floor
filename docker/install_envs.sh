#!/bin/sh
# Usage: install_envs.sh LOCK_DIR VENV_ROOT
# Shared by the image build and by pods that bootstrap from a stock image.
# ENVIRONMENTS selects which of "train vllm quant" to build (default: all).
set -eu

locks=$1
root=$2
wheels="${UV_CACHE_DIR:-$HOME/.cache/uv}/wheels-extra"
flash_wheel="flash_attn-2.8.3.post2+cu12torch2.8cxx11abiTRUE-cp312-cp312-linux_x86_64.whl"
flash_sha256="61ab39b7038d6a05cb97664f3481a92ced300d11aa14529ae3b675300a99f5e6"
flash_url="https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3.post2"

export UV_HTTP_TIMEOUT=300 UV_CONCURRENT_DOWNLOADS="${UV_CONCURRENT_DOWNLOADS:-4}"

retry() {
    attempt=1
    until "$@"; do
        [ "$attempt" -ge 8 ] && return 1
        attempt=$((attempt + 1))
        sleep 5
    done
}

environments="${ENVIRONMENTS:-train vllm quant}"

wanted() {
    case " $environments " in *" $1 "*) return 0 ;; *) return 1 ;; esac
}

for pair in train:gpu vllm:vllm quant:quant; do
    wanted "${pair%:*}" || continue
    env="$root/${pair%:*}"
    uv venv --allow-existing --python 3.12 "$env"
    retry uv pip sync --python "$env/bin/python" "$locks/requirements-${pair#*:}.lock"
done

if wanted train; then
    mkdir -p "$wheels"
    if ! echo "$flash_sha256  $wheels/$flash_wheel" | sha256sum -c --status 2>/dev/null; then
        retry curl -fsSL -C - -o "$wheels/$flash_wheel" \
            "$flash_url/$(echo "$flash_wheel" | sed 's/+/%2B/')"
        echo "$flash_sha256  $wheels/$flash_wheel" | sha256sum -c
    fi
    uv pip install --python "$root/train/bin/python" --no-deps "$wheels/$flash_wheel"
    # bert_padding is what transformers imports; it needs packages the wheel only declares.
    "$root/train/bin/python" -c "import flash_attn.bert_padding, liger_kernel, math_verify, peft"
fi
if wanted vllm; then
    "$root/vllm/bin/python" -c "import math_verify; from vllm import LLM, SamplingParams"
fi
if wanted quant; then
    "$root/quant/bin/python" -c "from llmcompressor import oneshot"
fi
