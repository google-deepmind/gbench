# Agent's Last Exam (ALE v1.1) orchestrator image for gbench, built LOCALLY.
#
# Runs rdi-berkeley/agents-last-exam @ 2e91edd3cd26baa35a38127c90c8e5241dfbe62f in a
# Docker-out-of-Docker (DooD) container using its bundled terminus_2 agent wired to
# gbench's host-side EndpointRelay (placeholder OPENAI_API_KEY=EMPTY).
#
# Build (context = gbench/docker):
#   docker build -t gbench-agents-last-exam:2e91edd3 -f gbench/docker/agents_last_exam.Dockerfile gbench/docker
FROM ubuntu:24.04@sha256:33ceb71981b602c1a7443a53469e4dba065f7503eab3078a2d7a57a2ab987517

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1

ARG UBUNTU_SNAPSHOT=20260925T120000Z
ARG DOCKER_CLI_VERSION=5:29.8.1-1~ubuntu.24.04~noble
ARG ALE_COMMIT=2e91edd3cd26baa35a38127c90c8e5241dfbe62f

RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates \
    && sed -i -E "s#^URIs: http://(archive|security)\.ubuntu\.com/ubuntu/?\$#URIs: https://snapshot.ubuntu.com/ubuntu/${UBUNTU_SNAPSHOT}/#" /etc/apt/sources.list.d/ubuntu.sources \
    && test "$(grep -c "snapshot.ubuntu.com/ubuntu/${UBUNTU_SNAPSHOT}/" /etc/apt/sources.list.d/ubuntu.sources)" = 2 \
    && apt-get update && apt-get install -y --no-install-recommends --allow-downgrades \
        ca-certificates curl git gnupg python3 python3-venv \
    && install -m 0755 -d /etc/apt/keyrings \
    && curl -fsSL https://download.docker.com/linux/ubuntu/gpg -o /etc/apt/keyrings/docker.asc \
    && chmod a+r /etc/apt/keyrings/docker.asc \
    && echo "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.asc] https://download.docker.com/linux/ubuntu $(. /etc/os-release && echo $VERSION_CODENAME) stable" > /etc/apt/sources.list.d/docker.list \
    && apt-get update && apt-get install -y --no-install-recommends "docker-ce-cli=${DOCKER_CLI_VERSION}" \
    && rm -rf /var/lib/apt/lists/* \
    && mkdir -p /opt/gbench /opt/ale \
    && dpkg-query -W -f '${Package}=${Version}\n' > /opt/gbench/dpkg-versions.txt \
    && grep -qx "docker-ce-cli=${DOCKER_CLI_VERSION}" /opt/gbench/dpkg-versions.txt

RUN python3 -m venv /opt/ale/.venv \
    && /opt/ale/.venv/bin/pip install --no-cache-dir --upgrade pip setuptools wheel \
    && git clone https://github.com/rdi-berkeley/agents-last-exam.git /opt/ale/agents-last-exam \
    && git -C /opt/ale/agents-last-exam checkout --detach "${ALE_COMMIT}" \
    && /opt/ale/.venv/bin/pip install --no-cache-dir -e /opt/ale/agents-last-exam \
    && /opt/ale/.venv/bin/pip freeze --all | LC_ALL=C sort > /opt/ale/pip-freeze.txt

COPY agents_last_exam_run.py /opt/gbench/agents_last_exam_run.py

LABEL org.gbench.ale_commit="${ALE_COMMIT}" \
      org.gbench.docker_cli="${DOCKER_CLI_VERSION}" \
      org.gbench.ubuntu_snapshot="${UBUNTU_SNAPSHOT}"
