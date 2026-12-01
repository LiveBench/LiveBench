# The app sandbox (livebench/runners/long_agentic_app.py, livebench/runners/browser.py): the open sandbox image plus
# what a Next.js + Prisma + Postgres edit task needs. Build the base first, then this one from the repo root (the yarn
# cache is warmed from task baselines):
#
#   docker build -t livebench-sandbox:dev sandbox/
#   docker build -f sandbox/app/Dockerfile -t livebench-sandbox-app:dev .
#
# BASE names the base image (default: the tag above).
#
# Pin the result by digest in your runs, like the base image.
ARG BASE=livebench-sandbox:dev
FROM ${BASE}

# Node 22.14, yarn 4.13.0 (corepack, from the base image's /package.json; the baselines name no packageManager) and the
# Postgres 17 client tools all come from the base image.
ENV NEXT_TELEMETRY_DISABLED=1 CHECKPOINT_DISABLE=1 YARN_CACHE_FOLDER=/opt/yarn/cache
RUN pg_restore --version | grep -q ' 17\.'

# The yarn global folder every app is configured with (livebench/runners/long_agentic_app.py YARN_CONFIG_COMMANDS),
# owned by the agent user. Warmed from each task baseline's own lockfile so setup's `yarn install` mostly links from the cache.
RUN install -d -o ubuntu -g ubuntu /opt/yarn/global /opt/yarn/cache
COPY tasks/long_agentic/giftaid/baseline/baseline.tar.gz /tmp/warm/giftaid.tar.gz
COPY tasks/browser/c28_atlas_workload_rollup/fixture/atlas.tar.gz /tmp/warm/atlas.tar.gz
RUN set -eux; chown -R ubuntu:ubuntu /tmp/warm; \
    for t in /tmp/warm/*.tar.gz; do \
        d="/tmp/warm/$(basename "$t" .tar.gz)"; mkdir -p "$d"; tar -xzf "$t" --strip-components=1 -C "$d"; chown -R ubuntu:ubuntu "$d"; \
        su ubuntu -s /bin/bash -c "cd '$d' && export PATH='$PATH' YARN_CACHE_FOLDER='$YARN_CACHE_FOLDER' && \
            yarn config set nodeLinker node-modules && yarn config set enableGlobalCache true && \
            yarn config set globalFolder /opt/yarn/global && yarn config set nmMode hardlinks-global && \
            yarn --version | grep -qx 4.13.0 && yarn install"; \
    done; rm -rf /tmp/warm; \
    # The atlas schema pins an absolute client output path, so the warm-up generates a client there; setup replaces
    # the whole app directory anyway. Prisma's telemetry state goes too (CHECKPOINT_DISABLE stops it being written).
    rm -rf /home/ubuntu/atlas_board /home/ubuntu/.cache/checkpoint-nodejs /home/ubuntu/.cache/prisma-nodejs
