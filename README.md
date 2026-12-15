# DeepSquat

[![tests](https://github.com/vizmap55/movement_analysis_ai/actions/workflows/tests.yml/badge.svg)](https://github.com/vizmap55/movement_analysis_ai/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/Python-3.13-3776AB)
![PyTorch](https://img.shields.io/badge/PyTorch-CUDA-EE4C2C)
![Transformers](https://img.shields.io/badge/Hugging%20Face-Transformers%205-FFD21E)
![License](https://img.shields.io/badge/license-MIT-green)

**비전 파운데이션 모델로 스쿼트 자세를 실시간 판정하는 웹 앱**

웹캠 앞에서 스쿼트를 하면 반복 횟수를 세고, 반복마다 자세가 맞는지 판정합니다.
틀린 부위는 영상 위에 **빨간 선**으로 표시하고, 화면 옆 패널에서 **무엇이 왜 틀렸는지와 고치는 방법**을 설명합니다.
세트가 끝나면 Gemini가 세트 전체를 보고 코칭 리포트를 써 줍니다.

## 실행 화면

![DeepSquat 실행 화면](docs/images/demo.gif)

샘플 스쿼트 영상을 **영상 파일로 해보기**로 넣어 분석한 실제 앱 화면입니다. 가장 낮은 지점에서 엉덩이가 무릎보다 허벅지 길이의 32%만큼 높아 '앉는 깊이'를 교정 필요로 판정하고 허벅지를 빨간 선으로 표시합니다. 세트가 끝나면 코칭 요약과 반복 기록이 패널에 남습니다. 이 화면의 코칭은 Gemini 키 없이 실행한 규칙 기반 요약입니다.

## 주요 기능

- **실시간 관절 인식**: RT-DETR로 사람을 찾고 ViTPose로 관절 17개를 추정 (RTX 2080 SUPER에서 약 23 FPS)
- **반복 자동 카운트**: 무릎 각도로 동작하는 상태 머신 (서기 → 내려가기 → 올라오기)
- **반복별 자세 판정**: 측면은 앉는 깊이와 상체 기울기, 정면은 무릎 모임
- **빨간 선 피드백**: 기준을 벗어난 신체 부위를 영상 위에 빨간 선으로 표시
- **설명 패널**: 반복마다 측정값, 틀린 이유, 교정 방법, 가장 낮은 지점의 사진을 기록
- **AI 코칭**: 세트가 끝나면 키프레임과 측정값을 Gemini에 보내 원인과 교정법을 설명 (키가 없으면 규칙 기반 요약)
- **기록과 평가**: 세트 기록을 JSON으로 저장하고, 녹화 영상으로 정확도를 측정하는 평가 도구 제공

## 동작 방식

```mermaid
flowchart LR
    subgraph Browser["브라우저"]
        CAM["웹캠"] --> SEND["프레임을 JPEG로 전송"]
        UI["화면 표시<br/>관절 선, 빨간 선, 설명 패널"]
    end
    subgraph Server["Python 서버 (GPU)"]
        DET["RT-DETR<br/>사람 찾기"] --> POSE["ViTPose<br/>관절 17개"]
        POSE --> ANG["관절 각도 계산<br/>떨림 보정"]
        ANG --> REP["반복 카운트<br/>상태 머신"]
        REP --> RULE["규칙 기반 판정"]
        REP -->|세트 종료| COACH["Gemini 코칭"]
    end
    SEND -->|WebSocket| DET
    RULE -->|판정 결과| UI
    COACH -->|코칭 리포트| UI
```

| 흐름 | 하는 일 | 속도 |
|---|---|---|
| 실시간 루프 | 매 프레임 관절을 찾고 각도를 계산해 반복이 끝날 때마다 즉시 판정 | 약 23 FPS |
| 세트 종료 후 | 반복별 최저점 사진과 측정값을 Gemini에 보내 코칭 문장 생성 | 세트당 1회 |

## 판정 기준

| 항목 | 촬영 방향 | 기준 (초기값) | 틀리면 빨간 선이 그려지는 곳 |
|---|---|---|---|
| 앉는 깊이 | 측면 | 가장 낮은 지점에서 엉덩이가 무릎 높이까지 내려감 | 허벅지 |
| 상체 기울기 | 측면 | 상체와 수직선 사이 각도 45° 이하 | 상체 |
| 무릎 모임 | 정면 | 무릎 간격이 발목 간격의 0.8배 이상 | 양쪽 다리 |

기준값은 모두 [configs/default.yaml](configs/default.yaml)에 있고 코드에는 숫자를 직접 쓰지 않습니다. 계산 방법은 [기술 명세서](docs/02-technical-spec.md)에 있습니다.

## 시작하기

**준비물**: NVIDIA GPU, 웹캠, Python 3.11 이상 (개발 환경은 3.13), Chrome 또는 Edge

```bash
git clone https://github.com/vizmap55/movement_analysis_ai.git
cd movement_analysis_ai

python -m venv .venv
.venv\Scripts\activate

pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt

python -m deepsquat
```

- PyTorch 설치 명령은 [pytorch.org](https://pytorch.org/get-started/locally/)에서 자신의 CUDA 버전에 맞게 고르세요.
- 처음 실행하면 모델(약 500MB)을 내려받습니다. 준비가 끝나면 브라우저에서 `http://127.0.0.1:8000`이 자동으로 열립니다.
- AI 코칭을 쓰려면 `.env.example`을 `.env`로 복사하고 [Google AI Studio](https://aistudio.google.com/apikey)에서 받은 키를 `GEMINI_API_KEY`에 넣으세요. 키가 없어도 나머지 기능은 모두 동작합니다.

### 사용 방법

1. 위쪽에서 촬영 방향(측면 또는 정면)을 고릅니다.
2. **카메라 켜기**를 누르고 브라우저의 카메라 권한을 허용합니다.
3. 머리부터 발끝까지 화면에 들어오도록 2~3m 떨어져 섭니다.
4. 스쿼트를 합니다. 틀린 자세는 바로 빨간 선과 문구로 표시되고, 반복이 끝날 때마다 오른쪽 패널에 결과가 쌓입니다.
5. 5초 이상 서 있거나 **세트 끝내기**를 누르면 세트가 끝나고 코칭 리포트가 나옵니다.

웹캠 대신 **영상 파일로 해보기**를 눌러 녹화한 영상을 넣을 수도 있습니다.

### 실행 옵션

| 옵션 | 설명 |
|---|---|
| `--view side` / `--view front` | 시작할 때의 촬영 방향 |
| `--host 127.0.0.1` | 서버 주소. 기본값은 내 PC에서만 접속할 수 있는 `127.0.0.1`입니다. 브라우저는 `localhost`나 `127.0.0.1`로 접속했을 때만 카메라를 켜 주므로 보통 바꿀 필요가 없습니다 |
| `--port 8080` | 서버 포트 |
| `--no-browser` | 브라우저를 자동으로 열지 않음 |
| `--config 경로` | 다른 설정 파일 사용 |

## 개발하며 해결한 문제

**1. ViTPose 전처리 병목 (13.3ms → 0.6ms)**
Transformers의 ViTPose 전처리는 사람 영역을 잘라 펴는 작업(아핀 변환)을 scipy로 픽셀마다 계산해 프레임당 13ms가 걸렸습니다.
같은 변환 행렬을 OpenCV `warpAffine`으로 계산하고 정규화를 GPU에서 하도록 바꿔 약 22배 빨라졌습니다. 관절 좌표 차이는 0.012픽셀로 결과는 같습니다.

**2. 정면에서는 무릎 각도가 보이지 않는 문제**
정면에서 앉으면 허벅지가 카메라 쪽으로 향해서, 2D 화면 속 엉덩이-무릎-발목은 거의 일직선으로 남습니다. 그래서 각도로는 반복을 셀 수 없습니다.
서 있을 때의 허벅지·정강이 세로 길이를 기준으로 잡고, 앉을 때 화면에서 짧아진 비율(원근 단축)로 기울기를 거꾸로 계산해 무릎 각도를 추정했습니다.
처음에는 어깨 너비로 길이를 정규화했는데, 몸을 조금만 돌려도 어깨 너비가 줄어 기준이 틀어졌습니다. 몸을 돌려도 변하지 않는 세로 픽셀 길이로 바꿔 해결했습니다.

**3. 실시간성과 정확도의 균형**
RT-DETR 사람 검출은 프레임당 약 42ms로 무겁습니다. 5프레임마다 한 번만 검출하고, 그 사이에는 직전 관절 위치로 사람 영역을 따라가게 했습니다.
여러 사람이 보이면 직전에 추적하던 사람과 가장 많이 겹치는 사람을 골라, 뒤에 지나가는 사람에게 넘어가지 않게 했습니다.

**4. 정면에서 뒤로 걸어가면 앉은 것으로 착각하는 문제**
정면 모드는 다리가 화면에서 짧아지는 정도로 앉은 깊이를 추정합니다. 그런데 카메라에서 멀어져도 다리가 짧아 보여서, 뒤로 걷기만 해도 20초 넘게 "내려가는 중"이 뜬 뒤 반복 1회로 셌습니다.
스쿼트 중에는 발이 움직이지 않는다는 점을 이용해, 발목이 움직이면 진행 중인 반복을 버리고 발이 멈춘 뒤 기준 길이를 새로 잡도록 했습니다.

## 프로젝트 구조

```
movement_analysis_ai/
├── deepsquat/
│   ├── __main__.py      실행 시작점 (python -m deepsquat)
│   ├── server.py        웹 서버 (FastAPI, WebSocket)
│   ├── analyzer.py      프레임 분석 파이프라인
│   ├── pose.py          사람 검출(RT-DETR) + 관절 인식(ViTPose) + 추적
│   ├── angles.py        관절 각도, 떨림 보정, 정면 무릎 각도 추정
│   ├── rep_counter.py   반복 카운트 상태 머신
│   ├── rules.py         자세 판정 규칙과 설명 문구
│   ├── coach.py         Gemini 코칭과 규칙 기반 요약
│   ├── session.py       세트 기록 저장
│   ├── evaluation.py    녹화 영상 정확도 평가
│   ├── drawing.py       키프레임에 관절 선 그리기
│   ├── keypoints.py     COCO 관절 번호와 뼈대 연결
│   ├── config.py        설정 파일 읽기와 검증
│   └── web/             브라우저 화면 (HTML, CSS, JavaScript)
├── configs/default.yaml 판정 기준값, 모델, 서버 설정
├── tests/               단위·통합 테스트 (pytest)
├── docs/                요구사항, 기술 명세, 평가 계획, 개발 일지
└── data/                평가용 영상(Git 제외)과 정답 라벨
```

## 테스트

```bash
pytest
```

각도 계산, 반복 카운트, 판정 규칙, 추적, 분석 파이프라인, 코칭 대체 동작, 기록 저장, 평가 지표, WebSocket 서버를 검사합니다.
테스트는 수학적으로 만든 가짜 자세를 쓰므로 GPU 없이 돌고, GitHub Actions에서 자동으로 실행됩니다.

## 정확도 평가

직접 촬영한 영상을 `data/raw/`에, 정답 라벨을 `data/labels/`에 넣고 실행합니다.

```bash
python -m deepsquat.evaluation
```

반복 카운트 정확도, 항목별 정확도·정밀도·재현율, 평균 FPS를 `outputs/eval/report.md`로 저장합니다. 라벨 형식은 [평가 계획](docs/03-evaluation.md)에 있습니다.

## 기술 스택

| 영역 | 기술 |
|---|---|
| 사람 검출 | RT-DETR ([PekingU/rtdetr_r50vd_coco_o365](https://huggingface.co/PekingU/rtdetr_r50vd_coco_o365)) |
| 관절 인식 (비전 파운데이션 모델) | ViTPose ([usyd-community/vitpose-base-simple](https://huggingface.co/usyd-community/vitpose-base-simple)) |
| AI 코칭 (VLM) | Google Gemini (`google-genai`) |
| 딥러닝 | PyTorch (CUDA, FP16), Hugging Face Transformers 5 |
| 서버 | FastAPI, Uvicorn, WebSocket |
| 화면 | HTML, CSS, JavaScript (빌드 도구 없음) |
| 영상 처리 | OpenCV, NumPy |
| 테스트 | pytest, GitHub Actions |

## 개발 로드맵

- [x] M0. 주제 선정, 설계, 문서화
- [x] M1. 개발 환경 구축 (PyTorch GPU, 모델 다운로드)
- [x] M2. 웹캠 + 관절 인식
- [x] M3. 관절 각도 계산 + 반복 카운트
- [x] M4. 규칙 기반 자세 판정 + 웹 화면 피드백 (빨간 선, 설명 패널)
- [x] M5. Gemini 코칭 리포트
- [ ] M6. 데이터 수집 + 정확도 평가 (평가 도구 완성, 촬영 예정)

## 문서

| 문서 | 내용 |
|---|---|
| [요구사항 정의서](docs/01-requirements.md) | 목표, 범위, 기능·비기능 요구사항, 마일스톤 |
| [기술 명세서](docs/02-technical-spec.md) | 아키텍처, 모델 선정, 알고리즘, 통신 형식, 설정값 |
| [평가 계획](docs/03-evaluation.md) | 평가 데이터, 지표, 비교 실험, 결과 |
| [개발 일지](docs/devlog.md) | 날짜별 진행 기록 |

## 알아 두기

학습용 프로젝트이며 의학적 진단이나 전문 트레이너의 지도를 대신하지 않습니다.
영상은 내 PC에서만 처리합니다. AI 코칭을 켜면 세트당 최저점 사진 최대 6장과 측정값만 Gemini로 보냅니다.

## 라이선스

[MIT](LICENSE)
