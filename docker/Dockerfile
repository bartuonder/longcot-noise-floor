# syntax=docker/dockerfile:1.7
FROM ghcr.io/astral-sh/uv:0.13.7 AS uv

FROM python:3.12-slim-bookworm@sha256:44cf1793efa7c7a476bb0f2cff81443f4a072c90c1cb127e2924933daa3e8c64

LABEL org.opencontainers.image.title="longcot-noise-floor" \
      org.opencontainers.image.authors="Bartu Önder" \
      org.opencontainers.image.source="https://github.com/bartuonder/longcot-noise-floor" \
      org.opencontainers.image.licenses="MIT"

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        curl git hardlink libgomp1 openssh-server rsync \
    && rm -rf /var/lib/apt/lists/* \
    && mkdir -p /run/sshd

COPY --from=uv /uv /usr/local/bin/uv
COPY docker/install_envs.sh requirements-gpu.lock requirements-vllm.lock \
    requirements-quant.lock /opt/build/

# The cache mount survives failed builds; hardlink then deduplicates the three venvs.
RUN --mount=type=cache,target=/root/.cache/uv \
    UV_LINK_MODE=copy sh /opt/build/install_envs.sh /opt/build /opt/venvs \
    && hardlink --quiet /opt/venvs

ENV PYTHONUNBUFFERED=1
COPY --chmod=755 docker/start.sh /usr/local/bin/start.sh
WORKDIR /workspace
EXPOSE 22
ENTRYPOINT ["/usr/local/bin/start.sh"]
CMD ["sleep", "infinity"]
