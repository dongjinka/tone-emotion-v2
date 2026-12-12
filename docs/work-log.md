# 작업 기록

## 2026-12-12
- 저장소 생성. v1(`tone-emotion` 커밋 `8e09ee3`, Final CV를 실제로 돌린 커밋)의 코드와 고정 입력을 가져왔다. Kaggle 경로, v1 문서, 쓰지 않는 옛 분할 파일, 감사 산출물은 가져오지 않았다. 환경 이미지 작업(v1 `5deee11`)은 GPU에서 검증되지 않아 가져오지 않고, v1에서 검증된 경로(nvidia/cuda 13.2.1 기반 이미지에서 uv sync)를 쓴다.
- 설계 확정: `docs/design.md`. 근거는 `docs/research/`.
- `docs/design.md` 8절의 CREMA-D 보조 지표 두 개(하위 화자, 투표 분포 적합)는 평가 코드의 커밋이 학습 커밋과 같아야 해서 `src/evaluate.py`에 넣지 않고, `scripts/aux_metrics.py`가 `oof_predictions.csv`에서 사후 계산한다. 정의는 test 예측이 생기기 전에 design.md 8절에 고정한 것이다.
