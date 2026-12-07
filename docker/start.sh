#!/bin/sh
set -eu

if [ -n "${PUBLIC_KEY:-}" ]; then
    install -d -m 700 /root/.ssh
    printf '%s\n' "$PUBLIC_KEY" >> /root/.ssh/authorized_keys
    chmod 600 /root/.ssh/authorized_keys

    # Login shells over SSH do not inherit the container environment.
    (umask 077 && export -p | grep -E '^export (HF_|IMAGE_DIGEST|RUNPOD_|WANDB_)' \
        > /etc/profile.d/pod-env.sh || true)

    ssh-keygen -A
    /usr/sbin/sshd
fi

exec "$@"
