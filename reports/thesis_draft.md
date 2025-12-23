# EV Fault GPT 졸업논문용 상세 정리 (Expanded Draft)

> 목적: 논문 본문(서론~결론)을 빠르게 작성할 수 있도록 **구성, 논리, 수치, 산출물 위치**를 최대한 상세히 정리한 문서이다. 필요 시 본 문서를 그대로 논문 초안으로 확장하고, 그림/표 파일을 연결하여 최종 원고를 완성한다.

---

## 0. 한눈에 보는 요약 (Executive Summary)

본 연구는 EV 구동계의 영구자석 동기모터(PMSM) 10Hz 시계열 데이터를 이용하여 **고장 진단 → 확률 보정 → 설명가능성(XAI) → 운전자 피드백 → 실시간 시뮬레이션**까지 이어지는 엔드-투-엔드 파이프라인을 구현하였다. 데이터 전처리(리샘플링/윈도우링/스케일링), 1D-CNN 분류기 학습, Temperature Scaling 기반 Calibration, Grad-CAM/Saliency 기반 설명, LLM 기반 운전자 안내, Streamlit 시뮬레이터가 유기적으로 연결되며, 재현 가능한 코드 구조와 산출물(지표/그림/표)을 제공한다.

핵심 성능 (cnn_baseline.pt, test 기준):
- Accuracy: 0.9765
- Macro F1: 0.9606
- Weighted F1: 0.9764
- Calibration 개선: ECE 0.1973 -> 0.0417

논문에 바로 사용할 수 있는 산출물:
- `reports/figures/` (혼동행렬, 클래스 분포, Calibration, Grad-CAM 등)
- `reports/tables/` (LaTeX 및 Word 표)
- `reports/metrics/` (정량 지표 JSON/CSV)

---

## 1. 연구 배경 및 문제 정의

### 1.1 배경
EV 구동계는 전기모터 및 인버터 계통의 이상이 안전성과 직결되는 핵심 시스템이다. 운전 중 발생할 수 있는 고장은 즉각적인 조치가 필요한 경우가 많으며, 단순히 “고장 여부”를 넘어 **고장 유형과 근거를 설명**할 수 있어야 한다.

### 1.2 문제 정의
- 시계열 센서 데이터는 다변수·비선형·노이즈가 존재하는 복잡한 형태.
- 고장 유형별 샘플 불균형 문제로 분류 성능의 편향 가능성.
- 모델이 높은 정확도를 보이더라도 확률이 과신되면 운전자 안내 품질 저하.
- 블랙박스 모델의 설명 부재는 실제 차량 적용 시 신뢰도 하락 요인.

### 1.3 연구 목표
1) 10Hz PMSM 시계열 데이터를 기반으로 고장 유형을 분류한다.  
2) 확률 보정을 통해 모델 신뢰도(캘리브레이션)를 개선한다.  
3) 설명가능성 기법(Grad-CAM/Saliency)을 통해 판단 근거를 제시한다.  
4) LLM 기반 운전자 안내를 설계하고, 실시간 데모 환경을 구축한다.  

---

## 2. 데이터셋 및 전처리

### 2.1 데이터 개요
- 데이터 위치: `data/raw/pmsm/PMSM-inverter-fault-diagnosis-1.0.0/raw_data/`
- 센서 채널: `i_a`, `i_b`, `VDC`, `IDC`, `T1`, `T2`, `T3`, `VD`
- 라벨 클래스: `F0 ~ F8` (총 9 클래스)
  - 세부 고장 정의는 원본 데이터셋 문서에 따라 규정됨.

### 2.2 스키마 매핑
`src/ingest/schema.py`에서 표준 스키마를 정의하고, 다양한 원본 컬럼명을 표준으로 매핑한다.
- 예: `Ia -> i_a`, `Ib -> i_b`, `FDD -> label`
- `time` 컬럼이 없는 경우 10Hz 기준으로 가상 타임스탬프 생성

### 2.3 전처리 파이프라인
`src/features/build_features.py`에서 일괄 수행.

1) **IQR 클리핑**
- 각 센서 채널에 대해 이상치 제거
- 사분위수(Q1, Q3) 기반으로 [Q1-1.5*IQR, Q3+1.5*IQR] 범위 밖 값 clip

2) **10Hz 리샘플링**
- 시간축을 0.1초(100ms) 단위로 리샘플
- 채널 값: 평균 -> 보간
- 라벨: forward fill

3) **시간 기반 분할 (safe_time_split)**
- Train/Val/Test = 60/20/20
- 시간 순서를 유지하여 leakage를 방지
- 각 split에 라벨 커버리지가 유지되도록 분할 조정

4) **윈도우링 (windowing)**
- window_size = 100 (10초)
- step = 1
- 라벨 전략 = `any_positive`
  - 윈도우 내 비정상 라벨이 존재하면 비정상 라벨 중 최빈값 선택
  - 모두 정상일 경우 마지막 시점 라벨 사용

5) **스케일링**
- Train 데이터로만 `StandardScaler` fit
- Val/Test에는 동일 scaler 적용

6) **라벨 인코더 저장**
- `data/processed/label_encoder.joblib`

---

## 3. 데이터 분포 및 통계

### 3.1 데이터 규모
- Train: 6,434 윈도우
- Val: 2,078 윈도우
- Test: 2,083 윈도우

### 3.2 클래스 분포 (Test)
| Class | Count |
|---|---:|
| F0 | 760 |
| F1 | 189 |
| F2 | 225 |
| F3 | 82 |
| F4 | 69 |
| F5 | 83 |
| F6 | 171 |
| F7 | 347 |
| F8 | 157 |

시각화:
- `reports/figures/class_distribution_test.png`

### 3.3 불균형 문제
- F0(정상) 및 F7 샘플이 상대적으로 많음
- F3/F4/F5는 상대적으로 적음
- 이를 보완하기 위해 class_weight_power를 적용해 학습 손실을 조정

---

## 4. 모델 설계

### 4.1 모델 개요
모델은 1D-CNN + Residual 블록 구조로, 시계열 패턴을 로컬 필터로 추출한 뒤 잔차 연결을 통해 안정적인 학습을 유도한다.

### 4.2 구조 세부
`src/models/model_1dcnn.py`
- Input: (C=8, L=100)
- Convolution + BatchNorm + ReLU
- ResidualBlock 포함
- Aggregation: avgmax (avg pool + max pool concat)
- Head: FC + Dropout + FC

### 4.3 하이퍼파라미터
`experiments/cnn_best_config.yaml`
- hidden_channels: [96, 192, 256]
- kernel_sizes: [11, 7, 3]
- dilations: [1, 2, 2]
- dropout: 0.2
- aggregation: avgmax
- head_hidden: 160

---

## 5. 학습 설정

### 5.1 학습 파라미터
- epochs: 60
- batch_size: 64
- lr: 2e-4
- weight_decay: 8e-5
- scheduler: cosine (T_max=50, min_lr=1e-5)
- grad clip: 1.0
- patience: 8
- label_smoothing: 0.05
- class_weight_power: 1.2

### 5.2 재현성
- 시드 고정
- config 기반 실행
- 결과 파일 자동 저장

---

## 6. 성능 평가

### 6.1 전체 성능 (Test)
- Accuracy: 0.9765
- Macro Precision: 0.9624
- Macro Recall: 0.9605
- Macro F1: 0.9606
- Weighted F1: 0.9764

### 6.2 클래스별 결과
| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| F0 | 0.9870 | 1.0000 | 0.9935 | 760 |
| F1 | 0.9890 | 0.9471 | 0.9676 | 189 |
| F2 | 1.0000 | 0.9689 | 0.9842 | 225 |
| F3 | 0.9383 | 0.9268 | 0.9325 | 82 |
| F4 | 0.9130 | 0.9130 | 0.9130 | 69 |
| F5 | 0.8830 | 1.0000 | 0.9379 | 83 |
| F6 | 1.0000 | 0.8947 | 0.9444 | 171 |
| F7 | 0.9637 | 0.9942 | 0.9787 | 347 |
| F8 | 0.9874 | 1.0000 | 0.9937 | 157 |

### 6.3 혼동행렬
- Count 기준: `reports/figures/confusion_matrix_counts.png`
- 정규화 기준: `reports/figures/confusion_matrix_normalized.png`

---

## 7. Calibration (Temperature Scaling)

### 7.1 필요성
확률 출력이 과신되는 경우 운전자 안내 시스템에서 위험할 수 있음. Calibration을 통해 예측 확률의 신뢰도를 높인다.

### 7.2 결과
- T = 0.6096
- Val: NLL 0.3655 -> 0.2540, ECE 0.1626 -> 0.0551
- Test: NLL 0.2911 -> 0.1136, ECE 0.1973 -> 0.0417

관련 그림:
- `reports/figures/reliability_diagram.png`

---

## 8. XAI (Explainability)

### 8.1 Grad-CAM
- 1D Grad-CAM 적용
- 모델 마지막 Conv 레이어 기반

예시:
- Sample index 770
- True=F1, Pred=F1
- Target layer: `features.11.conv2`
- 시각화: `reports/figures/gradcam_example.png`

### 8.2 Channel Saliency
- 입력 gradient 기반 평균 중요도
- 결과: `reports/figures/channel_saliency.png`

---

## 9. LLM 기반 운전자 피드백

### 9.1 설계 원칙
- 센서명/고장 코드 직접 노출 금지
- 안전 단계(CRITICAL)는 규칙 기반 메시지로 강제 override
- LLM 실패 시 fallback 메시지 제공

### 9.2 구현 위치
- `src/feedback/gpt_prompter.py`

---

## 10. Streamlit 시뮬레이터

### 10.1 구성
- 운전자 뷰: 상태 카드, 행동 지침, 음성 합성(TTS), 긴급 호출 버튼
- 연구자 뷰: 혼동행렬, Calibration 비교, Grad-CAM, Saliency

### 10.2 실행
```bash
streamlit run src/ui/app_streamlit.py --server.headless true --server.port 8501
```

---

## 11. 논문 작성 가이드

### 11.1 논문 구조 추천
1) 서론: 문제 정의, 연구 필요성
2) 관련 연구: PMSM fault diagnosis, 1D-CNN, calibration, XAI
3) 데이터 및 전처리
4) 모델/학습 방법
5) 실험/결과
6) 보정/설명/LLM
7) 결론 및 향후 과제

### 11.2 논문용 표/그림
- 표 (LaTeX/Word): `reports/tables/`
- 그림: `reports/figures/`

---

## 12. 재현 방법

### 12.1 환경 설치
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 12.2 전처리
```bash
.venv/bin/python - <<'PY'
from pathlib import Path
from src.features.build_features import build_npz
raw_dir = Path('data/raw/pmsm/PMSM-inverter-fault-diagnosis-1.0.0/raw_data')
out = build_npz(raw_dir, window_size=100, step=1)
print(out)
PY
```

### 12.3 학습
```bash
python scripts/train.py --config experiments/cnn_best_config.yaml
```

### 12.4 평가
```bash
python scripts/eval.py --checkpoint experiments/results/cnn_baseline.pt --split test --output reports/metrics/cnn_baseline_eval.json
```

---

## 13. 결론 요약
본 프로젝트는 EV PMSM 10Hz 시계열 데이터를 기반으로 고장 진단과 설명 가능성, 운전자 피드백, 실시간 데모까지 통합한 엔드-투-엔드 시스템을 구현하였다. 분류 성능은 테스트 기준 Accuracy 0.9765, Macro F1 0.9606을 달성했으며, Temperature Scaling으로 확률 신뢰도를 크게 개선했다. Grad-CAM 및 채널 Saliency는 모델 근거를 시각적으로 설명하고, LLM 기반 피드백은 운전자에게 이해 가능한 수준의 안내를 제공한다. 본 시스템은 EV 진단 AI의 재현성과 실용성을 동시에 확보한 사례로서 졸업논문 및 연구 확장에 충분한 기반을 제공한다.
