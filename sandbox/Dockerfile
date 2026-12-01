# The open sandbox image: a general-purpose Linux workstation for the model, plus the API server the harness drives.
# It reproduces the toolbox of the image the published scores were made on: Debian 12 (bookworm), Python 3.11.6 with
# that image's exact package set (agent-requirements.txt), Node 22.14, TeX Live, LibreOffice, pandoc, ImageMagick,
# Tesseract, ffmpeg, wkhtmltopdf and the same fonts.
#
# Deliberate differences from the scored image:
# - No desktop (X server, window manager, GUI apps): no task here drives a GUI.
# - No docker or aws CLIs: there is no daemon or account behind them.
# - Chromium from Debian, also on PATH as `google-chrome` (the scored image had Google Chrome, whose terms do not allow
#   a published image to carry it).
# - pytest in the model's python, for the coding tasks (the scored coding tasks brought their own environment).
# - No sudo for the model unless built with --build-arg AGENT_SUDO=1 (the scored image had it): with sudo a model can
#   read files the graders keep out of its reach.
#
# Everything the model may use is listed here; nothing else is in the image. Pin it by digest in your runs
# (--image <repo>@sha256:...): a result is only comparable to another made on the same image.
FROM python:3.11.6-bookworm

ENV DEBIAN_FRONTEND=noninteractive LANG=C.UTF-8 LC_ALL=C.UTF-8 PIP_DISABLE_PIP_VERSION_CHECK=1
# The agent's `pip install` is a user install: its scripts land in ~/.local/bin, which must be on PATH from the start
# (the persistent shell never re-reads ~/.profile).
ENV PATH=/home/ubuntu/.local/bin:/usr/lib/postgresql/17/bin:$PATH

# The model's toolbox. LibreOffice comes from bookworm-backports (25.2, as scored); the rest is bookworm.
RUN echo 'deb http://deb.debian.org/debian bookworm-backports main' > /etc/apt/sources.list.d/backports.list \
    && apt-get update && apt-get install -y --no-install-recommends \
        bash ca-certificates curl wget git git-lfs jq ripgrep fd-find bat fzf tree less nano vim unzip zip p7zip-full \
        unar xz-utils file procps psmisc lsof htop tmux rsync patch bc parallel shellcheck universal-ctags sqlite3 \
        dnsutils iproute2 net-tools openssh-client strace sudo xxd \
        build-essential pkg-config make \
        poppler-utils pandoc imagemagick tesseract-ocr tesseract-ocr-eng tesseract-ocr-osd ffmpeg wkhtmltopdf potrace \
        webp hunspell-en-us chromium openjdk-17-jre-headless \
        texlive-latex-base texlive-latex-recommended texlive-latex-extra texlive-fonts-recommended texlive-xetex \
        texlive-luatex texlive-pictures texlive-plain-generic texlive-bibtex-extra texlive-extra-utils latexmk biber \
        lmodern \
        fontconfig fonts-croscore fonts-dejavu-core fonts-freefont-ttf fonts-ipafont-gothic fonts-liberation \
        fonts-lmodern fonts-noto-color-emoji fonts-opensymbol fonts-roboto-unhinted fonts-tlwg-loma-otf fonts-unifont \
        fonts-urw-base35 fonts-wqy-zenhei \
        libmagic1 libzbar0 libpoppler-cpp-dev libtesseract-dev libleptonica-dev libsnappy-dev libspatialindex-dev \
        libgeos-dev libcairo2 libpango-1.0-0 libpangoft2-1.0-0 libgdk-pixbuf-2.0-0 libgl1 \
    && apt-get install -y --no-install-recommends -t bookworm-backports \
        libreoffice-writer libreoffice-calc libreoffice-impress libreoffice-draw libreoffice-core \
    && ln -s /usr/bin/chromium /usr/local/bin/google-chrome \
    && rm -rf /var/lib/apt/lists/*

# Selawik (Microsoft, OFL-1.1) and the fontconfig alias that maps CSS "Segoe UI" onto it, as in the scored image.
RUN set -eux; cd /tmp; curl -fsSL -o selawik.zip https://github.com/microsoft/Selawik/releases/download/1.01/Selawik_Release.zip; \
    echo '3f62c51e05e3b5a1e6241cf92a371f0be2ea1183aa87b30718bbd40832a8d423  selawik.zip' | sha256sum -c -; \
    mkdir -p /usr/share/fonts/truetype/selawik; python3 -m zipfile -e selawik.zip selawik; \
    cp selawik/*.ttf /usr/share/fonts/truetype/selawik/; chmod 644 /usr/share/fonts/truetype/selawik/*; rm -rf selawik*; \
    printf '<?xml version="1.0"?>\n<!DOCTYPE fontconfig SYSTEM "fonts.dtd">\n<fontconfig>\n  <alias binding="same"><family>Segoe UI</family><prefer><family>Selawik</family></prefer></alias>\n</fontconfig>\n' \
        > /etc/fonts/conf.d/60-segoe-ui-alias.conf; \
    fc-cache -f; fc-match 'Segoe UI' family | grep -qx Selawik

# Postgres 17 client tools (as scored; the app tasks' baseline dumps are pg_dump 17 archives, which an older pg_restore
# refuses). The per-pod server stays postgres:16 (livebench/harness/sandbox/*_backend.py).
RUN set -eux; install -d /usr/share/postgresql-common/pgdg; \
    curl -fsSL -o /usr/share/postgresql-common/pgdg/apt.postgresql.org.asc https://www.postgresql.org/media/keys/ACCC4CF8.asc; \
    echo "deb [signed-by=/usr/share/postgresql-common/pgdg/apt.postgresql.org.asc] https://apt.postgresql.org/pub/repos/apt bookworm-pgdg main" \
        > /etc/apt/sources.list.d/pgdg.list; \
    apt-get update && apt-get install -y --no-install-recommends postgresql-client-17 && rm -rf /var/lib/apt/lists/*; \
    pg_restore --version | grep -q ' 17\.'

# Node 22.14 on the default PATH, checked against the release's own SHASUMS256.txt; corepack (0.31, bundled) provides yarn
# and pnpm. As scored: no COREPACK_HOME (each user keeps its own ~/.cache/node/corepack) and a root /package.json naming
# yarn 4.13.0, which every directory without its own packageManager field inherits (pnpm there refuses, as it did).
ARG NODE_VERSION=22.14.0
RUN set -eux; arch="$(dpkg --print-architecture)"; case "$arch" in amd64) n=x64;; arm64) n=arm64;; *) exit 1;; esac; \
    cd /tmp; curl -fsSLO "https://nodejs.org/dist/v${NODE_VERSION}/node-v${NODE_VERSION}-linux-${n}.tar.xz"; \
    curl -fsSL "https://nodejs.org/dist/v${NODE_VERSION}/SHASUMS256.txt" | grep " node-v${NODE_VERSION}-linux-${n}.tar.xz\$" | sha256sum -c -; \
    tar -xJf "node-v${NODE_VERSION}-linux-${n}.tar.xz" -C /usr/local --strip-components=1 --no-same-owner; \
    rm -f "node-v${NODE_VERSION}-linux-${n}.tar.xz"; node --version
ENV COREPACK_ENABLE_DOWNLOAD_PROMPT=0
RUN corepack enable && corepack --version | grep -qx 0.31.0 \
    && printf '{\n  "packageManager": "yarn@4.13.0"\n}\n' > /package.json && chmod 644 /package.json

# The model's Python: the scored image's exact package set, no resolver (the list is already a complete closure), plus
# uv and the pip version it had.
COPY agent-requirements.txt /tmp/agent-requirements.txt
RUN pip install --no-cache-dir pip==26.2.1 uv==0.12.0 \
    && pip install --no-cache-dir --no-deps --extra-index-url https://download.pytorch.org/whl/cpu -r /tmp/agent-requirements.txt \
    && rm /tmp/agent-requirements.txt && python3 -c "import pandas, numpy, fitz, docx, openpyxl, weasyprint, torch"
# pytest, which the scored image did not have: the coding tasks here run their tests with the image's python (the
# model's run_tests tool and the grader sandbox), where the scored coding tasks brought their own environment.
RUN pip install --no-cache-dir --no-deps pytest==8.3.3 pluggy==1.5.0 iniconfig==2.0.0 && python3 -m pytest --version

# The API server's own runtime, kept apart from the model's python so a model `pip install` cannot break it.
RUN python3 -m venv /opt/sandbox/venv \
    && /opt/sandbox/venv/bin/pip install --no-cache-dir playwright==1.60.0 PyMuPDF==1.25.4 \
    && PLAYWRIGHT_BROWSERS_PATH=/opt/sandbox/browsers /opt/sandbox/venv/bin/playwright install --with-deps chromium \
    && rm -rf /var/lib/apt/lists/*
ENV PLAYWRIGHT_BROWSERS_PATH=/opt/sandbox/browsers

# The agent user `ubuntu`, uid 1000. No sudo by default (see the top of this file); --build-arg AGENT_SUDO=1 gives it
# passwordless sudo, as on a developer machine.
ARG AGENT_SUDO=0
RUN useradd -m -u 1000 -s /bin/bash ubuntu \
    && if [ "$AGENT_SUDO" = 1 ]; then echo 'ubuntu ALL=(ALL) NOPASSWD:ALL' > /etc/sudoers.d/ubuntu && chmod 440 /etc/sudoers.d/ubuntu; fi \
    && mkdir -p /var/lib/sandbox && chmod 700 /var/lib/sandbox \
    && su ubuntu -s /bin/bash -c "cd /home/ubuntu && export PATH='$PATH' && yarn --version" | grep -qx 4.13.0

COPY server.py /opt/sandbox/server.py
# html_to_pdf: the document tasks' HTML -> A4 PDF renderer (Paged.js in headless Chromium from the venv above). The
# Paged.js polyfill is vendored at the version and sha256 the tool pins (sandbox/tools/html_to_pdf.py).
COPY tools/html_to_pdf.py /opt/sandbox/tools/html_to_pdf.py
RUN curl -fsSL -o /opt/sandbox/tools/paged.polyfill.js https://unpkg.com/pagedjs@0.4.3/dist/paged.polyfill.js \
    && echo 'f59f361802416c770d549a647958649af2cf6601999924bc00e4f507dad5269f  /opt/sandbox/tools/paged.polyfill.js' | sha256sum -c - \
    && chmod 644 /opt/sandbox/tools/paged.polyfill.js \
    && printf '#!/bin/sh\nexec /opt/sandbox/venv/bin/python /opt/sandbox/tools/html_to_pdf.py "$@"\n' > /usr/local/bin/html_to_pdf \
    && chmod 755 /usr/local/bin/html_to_pdf
WORKDIR /home/ubuntu
EXPOSE 2200
HEALTHCHECK --interval=10s --timeout=3s CMD curl -fsS http://127.0.0.1:2200/test || exit 1
# libfaketime for the cli_longitudinal tasks' world clock: the driver runs the model's program on each turn's date with
# LD_PRELOAD (judges/coldchain/driver.py checks this file's sha256). The build is the one vendored in the PyPI wheel
# libfaketime==3.0.1 (GPL-2.0; source: https://github.com/simon-weber/python-libfaketime), x86_64 only.
RUN mkdir -p /opt/sandbox/faketime /tmp/ft && cd /tmp/ft \
    && printf 'libfaketime==3.0.1 --hash=sha256:5eed7c17f3d4ba0f6f828de4975f69a622b06b1e792674e6c1b069c0689fab79\n' > req.txt \
    && /opt/sandbox/venv/bin/pip download --no-cache-dir --no-deps --only-binary=:all: --require-hashes -r req.txt \
    && /opt/sandbox/venv/bin/python -m zipfile -e libfaketime-3.0.1-py3-none-any.whl x \
    && cp x/libfaketime/vendor/libfaketime/src/libfaketime.so.1 /opt/sandbox/faketime/libfaketime.so.1 \
    && echo '9fad4abddb8e48114e1e92a7de90b509cff5c7931ecaf1d50dcdebcd77e84f77  /opt/sandbox/faketime/libfaketime.so.1' | sha256sum -c - \
    && chmod 644 /opt/sandbox/faketime/libfaketime.so.1 && cd / && rm -rf /tmp/ft

CMD ["/opt/sandbox/venv/bin/python", "/opt/sandbox/server.py"]
