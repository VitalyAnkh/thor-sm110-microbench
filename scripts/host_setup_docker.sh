#!/usr/bin/env bash
set -euo pipefail

sudo apt-get update
sudo apt install -y nvidia-container curl jq git

if ! command -v docker >/dev/null 2>&1; then
  curl https://get.docker.com | sh
  sudo systemctl --now enable docker
fi

sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl daemon-reload
sudo systemctl restart docker

if [ -f /etc/docker/daemon.json ]; then
  sudo cp /etc/docker/daemon.json /etc/docker/daemon.json.bak.$(date +%Y%m%d_%H%M%S)
else
  echo '{}' | sudo tee /etc/docker/daemon.json >/dev/null
fi

sudo jq '. + {"default-runtime":"nvidia"}' /etc/docker/daemon.json \
  | sudo tee /etc/docker/daemon.json.tmp >/dev/null
sudo mv /etc/docker/daemon.json.tmp /etc/docker/daemon.json
sudo systemctl restart docker

sudo usermod -aG docker "$USER" || true
echo "Docker/NVIDIA runtime configured. You may need to log out/in or run: newgrp docker"
