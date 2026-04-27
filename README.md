# FocusLog

`MediaPipe Face Mesh`와 웹캠을 사용해서 졸음 상태를 감지하는 파이썬 시작 프로젝트입니다.

현재 버전은 다음 흐름으로 동작합니다.

1. 웹캠에서 얼굴을 찾습니다.
2. 양쪽 눈 랜드마크로 `EAR(Eye Aspect Ratio)`를 계산합니다.
3. EAR가 임계값보다 낮은 상태가 일정 시간 이상 이어지면 `DROWSY`로 표시합니다.

## 설치

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

`mediapipe` 설치가 현재 파이썬 버전에서 실패하면, `Python 3.11` 가상환경으로 다시 만드는 편이 가장 안정적입니다.

## 실행

```bash
python main.py
```

옵션 예시:

```bash
python main.py --camera-index 0 --ear-threshold 0.21 --alert-duration 1.2
```

## 조정 포인트

- `--ear-threshold`
  - 눈 감김 판정 민감도입니다.
  - 보통 `0.18 ~ 0.24` 범위에서 개인별로 조정하면 됩니다.
- `--alert-duration`
  - 눈을 감은 상태가 몇 초 이상 이어질 때 졸음으로 볼지 정합니다.
  - 보통 `1.0 ~ 1.8초` 정도부터 테스트해보면 좋습니다.

## 다음 단계 아이디어

- 하품 감지 추가
- 고개 숙임/꾸벅거림 감지 추가
- 집중도 점수 계산
- 공부 세션 로그 저장
- 경고음 또는 화면 알림 추가

## DAiSEE 학습

`DAiSEE` 다운로드가 끝나면, 아래 파일들로 바로 학습을 시작할 수 있습니다.

- `train_daisee.py`: 영상 분류 학습
- `inspect_daisee.py`: 폴더 구조와 라벨 분포 점검
- `requirements-train.txt`: 학습용 의존성

### 가정한 라벨 해석

이번 버전에서는 아래 이진 라벨 모드를 지원합니다.

- `blank_binary`
  - `Engagement 0,1 -> blank`
  - `Engagement 2,3 -> focused`
- `boredom_binary`
  - `Boredom 2,3 -> blank`
  - `Boredom 0,1 -> focused`
- `mind_wandering_binary` (추천)
  - `Engagement 0,1` 또는 `Boredom 2,3 -> blank`
  - 그 외 -> `focused`

`mind_wandering_binary`는 기존 `blank_binary`보다 양성 샘플이 더 많고, 멍때림에 가까운 `boredom` 정보까지 함께 써서 `blank F1`을 끌어올리기 좋습니다.

### 기대하는 데이터 구조

학습 스크립트는 아래 둘 다 자동으로 찾도록 만들어 두었습니다.

- `DAiSEE_ROOT/Train`, `DAiSEE_ROOT/Validation`, `DAiSEE_ROOT/Test`
- `DAiSEE_ROOT/Labels/TrainLabels.csv`, `ValidationLabels.csv`, `TestLabels.csv`

또는 `Dataset/Train`, `DataSet/Train` 형태도 찾습니다.

### 설치

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-train.txt
```

### 먼저 구조 점검

```bash
python inspect_daisee.py --data-root ./DAiSEE
```

### 학습 실행

```bash
python train_daisee.py --data-root ./DAiSEE
```

기본값은 `mind_wandering_binary`이고, binary 모드에서는 아래 조치가 자동으로 적용됩니다.

- `balanced sampler`
- `focal loss`
- 검증셋 기준 `blank threshold` 자동 튜닝
- `best.pt`를 `blank_f1` 기준으로 선택

기본 결과물은 실행 날짜 기준으로 `artifacts/daisee_blank/YYYY-MM-DD` 아래에 저장됩니다.

- `best.pt`
- `last.pt`
- `config.json`
- `metrics.json`

### 프레임을 미리 이미지로 만들어서 더 빠르게 학습하기

지금 파이프라인은 기본적으로 학습 중에 영상을 열어 프레임을 바로 뽑습니다. 반복 학습이 많다면 먼저 이미지를 뽑아두고 쓰는 쪽이 더 빠릅니다.

```bash
python extract_daisee_frames.py \
  --data-root ./DAiSEE \
  --output-root ./artifacts/daisee_frames \
  --num-frames 16 \
  --frame-size 112
```

이후 학습과 평가는 `--frames-root`를 주면 미리 저장된 이미지 폴더를 우선 사용합니다.

```bash
python train_daisee.py \
  --data-root ./DAiSEE \
  --frames-root ./artifacts/daisee_frames \
  --target-mode mind_wandering_binary \
  --output-dir ./artifacts/daisee_blank/2026-04-12_v3
```

```bash
python evaluate_daisee.py \
  --data-root ./DAiSEE \
  --run-dir ./artifacts/daisee_blank/2026-04-12_v3
```

`evaluate_daisee.py`는 `config.json`과 `best.pt`에 저장된 추천 `blank threshold`를 자동으로 읽습니다.

### 다른 학습 모드

```bash
python train_daisee.py --data-root /path/to/DAiSEE --target-mode engagement4
python train_daisee.py --data-root /path/to/DAiSEE --target-mode boredom4
python train_daisee.py --data-root /path/to/DAiSEE --target-mode boredom_binary
```

### 압축 손상 대응

압축 해제 중 일부 비디오가 손상되어 있어도, 현재 데이터 로더는 해당 클립을 경고만 출력하고 자동으로 건너뜁니다.

### 학습 후 테스트

```bash
python evaluate_daisee.py --data-root ./DAiSEE
```

`best.pt`가 있으면 그것을, 없으면 `last.pt`를 읽어서 `test_evaluation.json`을 같은 run 폴더에 저장합니다.

## iPhone 시뮬레이터 프로토타입

아이폰 가상환경에서 바로 눌러볼 수 있는 SwiftUI 프로토타입은 아래 경로에 있습니다.

- `ios/StudyFocusPrototype/StudyFocusPrototype.xcodeproj`

현재 프로토타입은 시뮬레이터에서 테스트 영상을 고른 뒤, 번들에 들어간 CoreML 모델로 `focused / blank`를 예측합니다.

### 1. PyTorch 체크포인트를 CoreML로 변환

```bash
python -m pip install coremltools
python export_coreml.py \
  --run-dir ./artifacts/daisee_blank/2026-04-12_v2
```

기본 출력물은 아래처럼 저장됩니다.

- `artifacts/daisee_blank/YYYY-MM-DD_vN/FocusLogBlankClassifier.mlpackage`

### 2. Xcode에 모델 넣기

1. `ios/StudyFocusPrototype/StudyFocusPrototype.xcodeproj`를 엽니다.
2. 방금 만든 `FocusLogBlankClassifier.mlpackage` 또는 `.mlmodel`을 프로젝트에 드래그합니다.
3. `FocusLog` 타깃에 포함되도록 체크합니다.

Xcode가 빌드할 때 자동으로 `.mlmodelc`로 컴파일합니다.

### 3. 시뮬레이터 실행

1. iPhone Simulator를 선택합니다.
2. `FocusLog` 스킴을 실행합니다.
3. 앱에서 `Pick Test Video`를 눌러 테스트 영상을 고릅니다.

프로토타입은 모델 이름을 아래 순서로 자동 탐색합니다.

- `FocusLogBlankClassifier`
- `FocusLogClassifier`
- `StudyFocusBlankClassifier`
- `StudyFocusClassifier`
- `FocusBlankClassifier`
- `FocusClassifier`

시뮬레이터에서는 라이브 카메라 대신 영상 파일 선택 방식으로 동작합니다.
