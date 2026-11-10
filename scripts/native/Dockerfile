FROM ubuntu:24.04
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends build-essential cmake libpcl-dev libceres-dev libopencv-dev libtbb-dev && rm -rf /var/lib/apt/lists/*
WORKDIR /work
