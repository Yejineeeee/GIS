#!/usr/bin/env bash
# Google Cloud VM(Ubuntu 24.04, e2-standard-4: vCPU 4, 메모리 16GB)에 웹 데모를 설치한다.
# 저장소를 받은 폴더에서 한 번 돌린다:  bash deploy/setup_vm.sh
#
# 미리 VM 으로 올려 둘 것 (저장소에 없는 파일, deploy/README.md 참고)
#   models/best.pt              연기 분할 모델 가중치
#   deploy/scenes/mountain/     시뮬레이터 프레임 38장 (sim_XXXX.png + .json)
#   deploy/scenes/residential/
#   data/geo_jagok/             용도지역, 건물
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT=$(pwd)

sudo apt-get update -y
sudo apt-get install -y python3-venv python3-dev build-essential cmake git curl libgl1 libglib2.0-0

# 1) 파이썬 환경. GPU 가 없으니 torch 는 CPU 빌드를 받는다
python3 -m venv .venv
.venv/bin/pip install -q --upgrade pip
.venv/bin/pip install -q torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cpu
.venv/bin/pip install -q ultralytics==8.4.202 pillow numpy shapely==2.2.0 pyproj==3.7.2

# 2) llama.cpp 를 소스로 빌드한다 (docs/device_measure.md 와 같은 방식)
if [ ! -x "$HOME/llama.cpp/build/bin/llama-server" ]; then
  git clone --depth 1 https://github.com/ggml-org/llama.cpp "$HOME/llama.cpp"
  cmake -S "$HOME/llama.cpp" -B "$HOME/llama.cpp/build" -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF
  cmake --build "$HOME/llama.cpp/build" --target llama-server -j 4
fi

# 3) Qwen2.5-VL-3B GGUF (모델 Q4_K_M + 이미지 인코더 f16)
mkdir -p "$HOME/models"
HF=https://huggingface.co/ggml-org/Qwen2.5-VL-3B-Instruct-GGUF/resolve/main
for f in Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf mmproj-Qwen2.5-VL-3B-Instruct-f16.gguf; do
  [ -f "$HOME/models/$f" ] || curl -L --fail -o "$HOME/models/$f" "$HF/$f"
done

# 4) 서비스 두 개. 둘을 합쳐 메모리 8GB 로 묶는다 (현장 기기 기준: CPU 4, 메모리 8GB)
sudo tee /etc/systemd/system/edgeeye.slice >/dev/null <<EOF
[Slice]
MemoryMax=8G
MemorySwapMax=0
EOF

sudo tee /etc/systemd/system/edgeeye-llama.service >/dev/null <<EOF
[Unit]
Description=EdgeEye llama-server (Qwen2.5-VL-3B Q4_K_M)
After=network.target
[Service]
User=$USER
Slice=edgeeye.slice
ExecStart=$HOME/llama.cpp/build/bin/llama-server -m $HOME/models/Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf --mmproj $HOME/models/mmproj-Qwen2.5-VL-3B-Instruct-f16.gguf -t 4 -tb 4 -c 8192 -np 1 --host 127.0.0.1 --port 8099
Restart=always
[Install]
WantedBy=multi-user.target
EOF

sudo tee /etc/systemd/system/edgeeye-web.service >/dev/null <<EOF
[Unit]
Description=EdgeEye web demo
After=edgeeye-llama.service
Requires=edgeeye-llama.service
[Service]
User=$USER
Slice=edgeeye.slice
WorkingDirectory=$ROOT
ExecStart=$ROOT/.venv/bin/python deploy/app.py --weights models/best.pt --host 0.0.0.0 --port 8800
Restart=always
[Install]
WantedBy=multi-user.target
EOF

sudo systemctl daemon-reload
sudo systemctl enable --now edgeeye-llama edgeeye-web
echo "설치 끝. 상태 확인: systemctl status edgeeye-llama edgeeye-web"
