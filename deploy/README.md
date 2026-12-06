# 웹 데모 배포

장면을 고르면 서버가 시뮬레이터 드론 사진 38장을 실제로 처리하고, 관제 대시보드로 보여 준다.
처리 순서는 연기 탐지, 위치와 오차 반경, 용도 조회, 판정, 설명 생성이다.
현장 기기 기준(CPU 4코어, 메모리 8GB, GPU 없음)과 같은 조건의 클라우드 VM 에서 돈다.

담당: 이예진 / 상태: VM 배포 완료(12/6)

## 구성

| 파일 | 하는 일 |
|---|---|
| `deploy/app.py` | 대시보드 서버를 불러 쓰고, 시작 화면, 장면 실행, 실행 상태를 더한다 |
| `deploy/start.html` | 시작 화면(`/`). 장면 두 개 중 하나를 골라 실행한다 |
| `deploy/panel.html` | 관제 화면(`/live`) 왼쪽 위의 진행 막대와 처리 기록 |
| `deploy/scenes.json` | 장면 두 개(산 안쪽 불, 주거지 쪽 불)의 사진 폴더, 지리 자료, 지도 가운데 |
| `deploy/setup_vm.sh` | VM 에 파이썬 환경, llama.cpp, GGUF 모델, 서비스 두 개를 설치한다 |

`src/dashboard`, `src/pipeline` 은 고치지 않는다. 파이프라인은 `run.py --vlm gguf` 를 그대로 부른다.

- 한 번에 한 장면만 돈다. 실행 중에 다른 사람이 누르면 기다리라고 알린다
- 같은 주소를 연 사람은 모두 같은 실행을 함께 본다. 새 실행이 시작되면 화면이 다시 읽힌다
- 실행 결과는 `deploy/runs/` 에 최근 5개만 남는다

## 저장소에 없는 파일

용량이나 이용 조건 때문에 저장소에 올리지 않는다. VM 에는 직접 복사한다.

| 경로 | 원본 |
|---|---|
| `models/best.pt` | `runs/smoke_1260_960/weights/best.pt` (운영 모델, 1,260장 960px) |
| `deploy/scenes/mountain/` | `sim/frames_scenario/` (발화점 37.468027, 127.103535) |
| `deploy/scenes/residential/` | `sim/frames_scenario2/` (아파트 쪽 50m, 37.468027, 127.102969) |
| `data/geo_jagok/` | 자곡동 용도지역과 건물 (V-World) |

AI Hub 사진은 데모에 넣지 않는다. 장면은 모두 시뮬레이터 화면이다.

## 로컬에서 돌리기

```
llama-server -m Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf --mmproj mmproj-Qwen2.5-VL-3B-Instruct-f16.gguf -t 4 -tb 4 -c 8192 -np 1 --port 8099
python deploy/app.py --weights models/best.pt --port 8810
```

## VM 에 올리기

1. VM 만들기: e2-standard-4(vCPU 4, 메모리 16GB), Ubuntu 24.04, 디스크 30GB, 서울 리전(asia-northeast3)
2. 방화벽: tcp:8800 만 연다
3. 코드(`git archive`)와 위 표의 파일을 `gcloud compute scp` 로 복사한다
4. `bash deploy/setup_vm.sh`
5. `http://<외부 IP>:8800` 접속

SSH 사용자 이름이 `admin` 이면 Ubuntu 의 `admin` 그룹과 겹쳐 접속이 거부된다.
`gcloud compute scp ... edgeeye@edgeeye-demo:/home/edgeeye/` 처럼 다른 이름을 붙인다.

`setup_vm.sh` 는 llama-server 와 웹 서버를 하나의 systemd slice 에 넣고 메모리를 8GB 로 묶는다.
VM 자체는 16GB 지만 데모가 쓰는 메모리는 현장 기기 기준을 넘지 않는다.

## 로컬 확인 (12/6, 이예진 노트북, llama-server 4스레드)

| 장면 | 결과 | 걸린 시간 |
|---|---|---|
| 산 안쪽 불 | 확정 1개(자연녹지), 정답과 12.9m, 오차 반경 31.1m 안 | 73초 |
| 주거지 쪽 불 | 알람 2개. a-0001 미확정 → 모호(자연녹지 75%, 제3종일반주거 25%, 반경 74.5m), a-0002 모호 → 확정(자연녹지 82%, 반경 24.8m). 둘 다 정답이 반경 안 | 109초 |

산 안쪽 불은 `results/demo_1130` 과 같은 결과다.

## VM 확인 (12/6, e2-standard-4, 서울 리전)

| 장면 | 결과 | 걸린 시간 |
|---|---|---|
| 산 안쪽 불 | 로컬과 같음(확정 1개, 정답과 12.9m, 반경 31.1m 안) | 113초 |
| 주거지 쪽 불 | 로컬과 같음(모호 1개 반경 74.5m, 확정 1개 반경 24.8m, 둘 다 정답이 반경 안) | 145초 |

- 데모 서비스 두 개(llama-server, 웹 서버)가 쓴 메모리는 최대 3.8GB 로, 8GB 제한 안이다
- 노트북보다 1.5배쯤 느리다. 사진 한 장 탐지가 약 1초라 대시보드에 "느려짐" 표시가 뜬다

## 한계

- 사진을 직접 올리는 기능은 없다. 위치 판정에는 사진과 함께 드론 위치, 고도, 카메라 각도, 그 지역 용도지역이 있어야 해서 미리 준비한 장면만 고를 수 있다
- 주거지 쪽 장면에서 같은 불이 알람 두 개로 나뉜다. 알람 갱신과 묶기는 파이프라인의 향후 과제다
- HTTPS 가 아니다(도메인 없음)
- 설명 모델 Qwen2.5-VL-3B 는 Qwen Research License 라 비상업 연구용으로만 쓴다
