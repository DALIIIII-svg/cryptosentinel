#!/bin/bash
# EC2 first boot (Ubuntu 24.04): Docker, Git, Python venv, make. Log: /var/log/cloud-init-output.log
set -eux
export DEBIAN_FRONTEND=noninteractive
apt-get update
apt-get install -y docker.io docker-compose-v2 git make python3-venv python3-pip unzip
systemctl enable --now docker
snap install aws-cli --classic
usermod -aG docker ubuntu
# Every shell on this machine uses the AWS settings file of the project
echo 'export CS_ENV_FILE=.env.aws' >> /home/ubuntu/.bashrc
touch /home/ubuntu/.cs-ready
