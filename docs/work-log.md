# 작업 기록

## 2026-12-12
- 저장소 생성. v1(`tone-emotion` 커밋 `8e09ee3`, Final CV를 실제로 돌린 커밋)의 코드와 고정 입력을 가져왔다. Kaggle 경로, v1 문서, 쓰지 않는 옛 분할 파일, 감사 산출물은 가져오지 않았다. 환경 이미지 작업(v1 `5deee11`)은 GPU에서 검증되지 않아 가져오지 않고, v1에서 검증된 경로(nvidia/cuda 13.2.1 기반 이미지에서 uv sync)를 쓴다.
- 설계 확정: `docs/design.md`. 근거는 `docs/research/`.
- `docs/design.md` 8절의 CREMA-D 보조 지표 두 개(하위 화자, 투표 분포 적합)는 평가 코드의 커밋이 학습 커밋과 같아야 해서 `src/evaluate.py`에 넣지 않고, `scripts/aux_metrics.py`가 `oof_predictions.csv`에서 사후 계산한다. 정의는 test 예측이 생기기 전에 design.md 8절에 고정한 것이다.
- 화자 ID probe 진단 추가 (`scripts/speaker_probe.py`, design.md 7절). SAC가 특징의 화자 정보를 줄였는지 해석하기 위한 진단이며 판정과 선택에 쓰지 않고 test 평가 뒤에만 돈다. 정의는 P1 결과를 보기 전에 사용자가 정했다. 학습 중인 커밋 `d60efd1`의 학습과 평가 경로(`src/`, `configs/`, `scripts/remote/`)는 바꾸지 않았고, 스크립트는 그 커밋과 `src/`, `configs/`가 같은 코드에서만 돈다.
