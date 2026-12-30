# EV Fault GPT

PMSM 10Hz 시계열 데이터를 기반으로, **EV 구동계 이상 진단 결과를 운전자에게 안전하고 이해하기 쉽게 전달**하기 위한 엔드-투-엔드 프로젝트입니다.

이 프로젝트는 단순히 분류 성능만 높이는 것이 아니라,
- 진단 신뢰도를 보정하고,
- 판단 근거(XAI)를 함께 제시하고,
- 운전자 행동 지침을 상황별로 다르게 안내하며,
- 데모 환경에서 실제 사용자 경험(UX)까지 검증하는
흐름으로 설계되었습니다.

**바로 써 보기**: <https://deephoon.github.io/EV-fault-GPT/> (설치와 로그인 없음, 판단은 브라우저 안에서 계산)

> 실험실 모터를 녹화한 데이터로 만든 시제품입니다. 실제 차와 연결되어 있지 않으며, 차량 경고등과 제조사 안내를 대신하지 않습니다.

---

## 1. 왜 이 프로젝트를 만들었는가

핵심 의도는 다음과 같습니다.

1. 모델이 맞추는 것만으로는 충분하지 않다.
2. 운전자는 “지금 무엇을 해야 하는지”를 바로 이해해야 한다.
3. 고위험 상황에서는 모델 자유도가 아니라 안전 규칙이 우선해야 한다.

즉, 이 프로젝트는 **성능(ML) + 신뢰(Calibration) + 설명(XAI) + 배려 있는 안내(UX)**를 동시에 만족하는 진단 경험을 목표로 합니다.

---

## 2. 문제 정의와 접근 방식

### 문제
- 다변량 시계열 고장 진단은 정확도 외에도 신뢰도와 설명 가능성이 중요함
- 확률 과신(overconfidence)은 사용자 안내 품질을 악화시킴
- 고장 코드/센서 원명을 그대로 전달하면 일반 운전자가 이해하기 어려움

### 접근
1. **전처리 표준화**: 스키마 정규화, 10Hz 리샘플링, 윈도우 생성
2. **분류 모델 학습**: 1D-CNN + Residual block
3. **확률 보정**: Temperature Scaling으로 NLL/ECE 개선
4. **설명 가능성**: Grad-CAM + Channel saliency
5. **피드백 생성**: LLM 기반 설명 + 안전 fallback/rule override
6. **실시간 UX 검증**: Streamlit 운전자/연구자 이중 뷰 시뮬레이터

---

## 3. 내가 어떻게 진행했는지 (프로젝트 진행 스토리)

### 3.1 데이터 파이프라인 확립
- CSV 스키마 차이를 흡수하는 매핑 레이어 구성
- 시간축 정렬, 이상치(IQR) 클리핑, 10Hz 리샘플링 적용
- 10초 윈도우(100 step), step=1로 학습 샘플 생성
- 라벨 전략 `any_positive` 적용으로 위험 징후를 더 민감하게 반영

### 3.2 모델/실험 체계 구축
- 1D-CNN + Residual 기반 분류기 구현
- class-weighted loss, label smoothing, gradient clipping, scheduler 반영
- YAML 기반 실험 설정 + 체크포인트/메트릭 자동 저장
- grid sweep으로 하이퍼파라미터 탐색

### 3.3 신뢰도/설명 가능성 강화
- Temperature Scaling으로 calibration 품질 개선
- Grad-CAM 및 채널 중요도 분석으로 예측 근거 시각화
- 연구자 관점에서 오판 사례를 추적 가능한 구조 구축

### 3.4 UX 중심 피드백 설계
- 운전자에게 고장 코드(F0 등)와 내부 변수명 직접 노출 금지
- 자연어 안내는 명확한 행동 지침 중심으로 구성
- **CRITICAL 단계는 rule 기반 메시지로 강제 override**
- LLM 실패 시 fallback 템플릿으로 서비스 연속성 보장

### 3.5 데모/시뮬레이터 완성
- 운전자 뷰: 상태 레벨, 지침, 서비스 메모, TTS
- 연구자 뷰: 혼동행렬, 보정 지표, Grad-CAM, saliency
- 시나리오별 단계 실행 + 로그 저장으로 재현 가능한 데모 제공

---

## 4. 설계 의사결정과 이유

| 설계 항목 | 선택 | 이유 |
|---|---|---|
| 윈도우 라벨링 | `any_positive` | 위험 신호를 놓치지 않기 위한 보수적 전략 |
| 모델 | 1D-CNN + Residual | 시계열 패턴 추출 성능과 구현 단순성 균형 |
| Calibration | Temperature Scaling | 분류 성능 유지하며 확률 신뢰도 개선 |
| 설명 | Grad-CAM + Saliency | “왜 그렇게 판단했는지”를 시각적으로 전달 |
| 피드백 | LLM + Rule hybrid | 유연한 설명력과 안전 통제력을 동시에 확보 |
| UI | Driver/Researcher 분리 | 소비자 경험과 분석자 워크플로우를 모두 만족 |

---

## 5. 현재 상태 (2026-03-27 기준)

### 실행 점검
- `python scripts/eval.py --checkpoint experiments/results/cnn_baseline.pt --split test --device cpu`
- 결과:
  - Accuracy: **0.9765**
  - Macro F1: **0.9606**
  - Weighted F1: **0.9764**

### Calibration 요약
- Validation: ECE `0.1626 -> 0.0551`
- Test: ECE `0.1973 -> 0.0417`

### Streamlit 데모
- 앱 실행 확인 완료 (`localhost:8501`)
- 점검 후 정상 종료

### 운전자 화면 (`web/`)
- 화면 바탕색이 위험 단계, 가운데 한 문장이 지금 할 일입니다. 마치면 단추를 눌러 다음 할 일로 넘어갑니다.
- 0.5초마다 최근 10초를 판단합니다. 같은 종류의 고장이 확률 0.8 이상으로 두 번 이어지면 알립니다. 그 전이라도 정상으로 보이지 않으면 「이상 신호를 확인하고 있습니다」로 바꿉니다.
- 과열은 정상이 네 번 이어지면 풀립니다. 단선과 단락은 신호가 사라져도 점검 전에는 운전하지 말라고 안내합니다.
- 센서 값이 학습 범위를 벗어난 구간은 판단하지 않고, 판단 모델이 멈추면 멈췄다고 알립니다. 두 경우 모두 정상으로 표시하지 않습니다.
- 할 일 문구는 [기아](https://ownersmanual.kia.com/full_webhelp/TAMEV/2026/ko_KR/topics/chapter1_9_7.html)와 [현대](https://ownersmanual.hyundai.com/full_webhelp/ne1n/2025/ko_kr/id5631daee8de.html) 전기차 사용 설명서의 안내를 따랐습니다.
- 정상 녹화 뒤에 고장 8가지를 이어 붙였을 때 3.5~6.5초 안에 맞는 종류로 알렸고, 정상 녹화 86초 동안 잘못 울리지 않았습니다. (`web/test/engine.test.mjs`)
- 내 CSV를 넣으면 고장으로 보이는 구간을 찾아 줍니다. 시간 열이 있으면 0.1초 간격인지 먼저 확인합니다. 파일은 서버로 보내지 않습니다.

### 고장 이름 바로잡음 (2026-12)
예전 데모는 F1~F8에 「베어링 진동」, 「배터리 전원」처럼 데이터에 없는 이름을 붙였습니다. 원본 녹화 파일과 값을 맞춰 아래로 고쳤습니다.

| 코드 | 실제 상태 | 종류 |
|---|---|---|
| F0 | 정상 | 정상 |
| F1 / F2 | 2번 위쪽 / 3번 아래쪽 스위치가 끊김 | 단선 |
| F3 / F4 / F5 | 1번 아래쪽 / 2번 위쪽 / 3번 위쪽 스위치가 붙음 | 단락 |
| F6 / F7 / F8 | 1번 / 1·2번 / 3번 스위치가 뜨거움 | 과열 |

- 온도 센서(T1~T3)는 숫자가 작을수록 뜨겁습니다. 예전 안내는 방향이 반대였습니다.
- 위험 단계는 고장 종류로 정합니다. 예전에는 확률이 높으면 모두 「대피」로 안내했습니다. Streamlit 데모는 확률이 0.75보다 낮으면 한 단계 낮추고, 0.85보다 낮으면 앞서 알린 높은 단계를 유지합니다.
- `PPT/`, `reports/`, `EV_Fault_GPT_report.docx`에는 예전 이름이 남아 있습니다.

### 한계
- 단락은 이어서 잰 시험 데이터가 고장마다 10초보다 짧아, 다른 상태와 섞인 구간으로만 확인했습니다.
- 실험실의 모터 한 대로 배웠습니다. 다른 모터나 실제 차에서는 확인하지 않았습니다.
- 학습한 녹화와 시험한 녹화는 고장마다 한 번에 이어서 잰 것입니다. 새로 잰 데이터에서는 정확도가 더 낮을 수 있습니다.

---

## 6. 빠른 실행 가이드

### 6.1 환경 준비
```bash
pip install -r requirements.txt
```

### 6.2 학습
```bash
python scripts/train.py --config experiments/cnn_best_config.yaml
```

### 6.3 평가 + 보정
```bash
python scripts/eval.py --checkpoint experiments/results/cnn_baseline.pt --split test --device cpu
```

### 6.4 운전자 화면 (웹)
```bash
cd web && python3 -m http.server 8000   # http://localhost:8000
npm test                                # 파이썬 결과와 같은지, 알림 규칙이 맞는지 확인
```
모델을 다시 학습했으면 웹용 파일을 새로 만듭니다.
```bash
python scripts/export_web.py --checkpoint experiments/results/cnn_baseline.pt
```

### 6.5 연구용 시뮬레이터
```bash
streamlit run src/ui/app_streamlit.py --server.headless true --server.port 8501
```

---

## 7. 프로젝트 구조

```text
ev-fault-gpt/
├── data/
├── experiments/
├── notebooks/
├── reports/
├── scripts/
├── src/
│   ├── ingest/
│   ├── features/
│   ├── data/
│   ├── models/
│   ├── train/
│   ├── eval/
│   ├── calibration/
│   ├── xai/
│   ├── feedback/
│   ├── ui/
│   └── utils/
├── tests/
├── web/
└── README.md
```

---

## 8. UX 관점에서 지킨 원칙

1. **불안을 키우지 않는 언어**: 위험을 숨기지 않되, 행동 지침을 명확하게 제시
2. **정보 과부하 방지**: 운전자에게는 핵심만, 연구자에게는 상세 지표 제공
3. **안전 우선 제어**: 고위험 단계는 모델 자유도를 제한하고 규칙 기반 안내 강제
4. **설명 가능한 신뢰**: “맞다/틀리다”를 넘어 “왜”를 보여주는 인터페이스

---

## 9. 알려진 이슈

- `scikit-learn` 직렬화 버전 불일치 경고(1.3.2 vs 1.4.2)
- Streamlit `use_container_width` deprecation 경고

두 항목은 실행 실패를 만들지는 않지만, 안정적 운영을 위해 버전/코드 정리가 필요합니다.

---

## 10. 다음 단계 제안

1. 다른 모터에서 잰 데이터로 다시 시험
2. 분할 전략 검증 강화(시간 일반화 관점)
3. README와 실험 리더보드 자동 동기화
4. Streamlit 경고 API(`width`) 반영
5. LLM 모델/프롬프트 설정 외부화 및 비용/지연 모니터링

---

## 11. 참고 실행 로그

- 오늘 실행 정리는 [`reports/notes/2026-03-27_execution_summary.md`](reports/notes/2026-03-27_execution_summary.md)에서 확인할 수 있습니다.

