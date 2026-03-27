# 실행 요약 (2026-03-27)

## 목적
- 현재 프로젝트의 실제 실행 가능 여부를 점검
- 평가 성능과 데모 앱 동작을 확인

## 수행 항목
1. 모델 평가 실행
- 명령어:
  - `python scripts/eval.py --checkpoint experiments/results/cnn_baseline.pt --split test --device cpu`
- 결과:
  - Accuracy: `0.9764762361977917`
  - Macro F1: `0.9606089914730968`
  - Weighted F1: `0.976370168620865`

2. Streamlit 시뮬레이터 실행
- 명령어:
  - `streamlit run src/ui/app_streamlit.py --server.headless true --server.port 8501`
- 결과:
  - `http://localhost:8501`에서 앱 실행 확인
  - 점검 후 프로세스 정상 종료

## 관찰된 경고
1. scikit-learn 직렬화 버전 경고
- `LabelEncoder`가 `1.3.2`에서 저장되었고 현재 실행 환경은 `1.4.2`

2. Streamlit API deprecation 경고
- `use_container_width` 파라미터가 2025-12-31 이후 제거 예정

## 결론
- 현재 코드베이스는 평가 및 데모 실행이 가능함
- 단기 개선 우선순위는 라이브러리 버전 정합성 확보와 Streamlit API 업데이트임
