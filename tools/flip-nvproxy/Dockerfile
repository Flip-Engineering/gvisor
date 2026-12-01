# syntax=docker/dockerfile:1
FROM ubuntu:24.04
RUN apt-get update && apt-get install -y --no-install-recommends \
      libgl1 libsm6 libvulkan1 libx11-6 libxfixes3 libxi6 libxkbcommon0 \
      libxrender1 libxxf86vm1 && \
    rm -rf /var/lib/apt/lists/*
