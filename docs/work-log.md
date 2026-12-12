# 작업 기록

## 2026-12-12
- 저장소 생성. v1(`tone-emotion` 커밋 `8e09ee3`, Final CV를 실제로 돌린 커밋)의 코드와 고정 입력을 가져왔다. Kaggle 경로, v1 문서, 쓰지 않는 옛 분할 파일, 감사 산출물은 가져오지 않았다. 환경 이미지 작업(v1 `5deee11`)은 GPU에서 검증되지 않아 가져오지 않고, v1에서 검증된 경로(nvidia/cuda 13.2.1 기반 이미지에서 uv sync)를 쓴다.
- 설계 확정: `docs/design.md`. 근거는 `docs/research/`.
- `docs/design.md` 8절의 CREMA-D 보조 지표 두 개(하위 화자, 투표 분포 적합)는 평가 코드의 커밋이 학습 커밋과 같아야 해서 `src/evaluate.py`에 넣지 않고, `scripts/aux_metrics.py`가 `oof_predictions.csv`에서 사후 계산한다. 정의는 test 예측이 생기기 전에 design.md 8절에 고정한 것이다.
- 화자 ID probe 진단 추가 (`scripts/speaker_probe.py`, design.md 7절). SAC가 특징의 화자 정보를 줄였는지 해석하기 위한 진단이며 판정과 선택에 쓰지 않고 test 평가 뒤에만 돈다. 정의는 P1 결과를 보기 전에 사용자가 정했다. 학습 중인 커밋 `d60efd1`의 학습과 평가 경로(`src/`, `configs/`, `scripts/remote/`)는 바꾸지 않았고, 스크립트는 그 커밋과 `src/`, `configs/`가 같은 코드에서만 돈다.
- vast.ai 인스턴스 65326566(RTX 3090 2개, $0.445/h)에서 커밋 `d60efd1`로 실행. Pilot(fold 0, seed 2026, P1) 16개 판정 모두 통과. 본 실행 P1 15쌍(03:09~04:03 UTC), P2 15쌍(04:08~05:2x UTC) 모두 complete, 실패 0. 게이트 통과 뒤 MELD 캐시를 올려 평가(predict, metrics)를 돌렸다. MELD 업로드는 프록시 ssh가 두 번 끊겨 인스턴스 직접 주소로 올렸다.
- 모니터 결함으로 Pilot이 끝난 뒤 인스턴스가 약 8시간 놀았다(12-11 19:01~12-12 03:08 UTC, 약 $3.8). 이후 상태 파일을 60초마다 읽는 감시로 바꿨다.
- 화자 ID probe는 커밋 `b4f8cac`를 올려 같은 인스턴스에서 돌렸다(exit 0).
- 결과 회수: `../vast_backups/v2_final_65326566_20261212/`. 파일 614개와 probe 6개의 sha256이 인스턴스와 같다. 학습 재개용 `last.pt` 60개(약 5.5 GB)는 Mac 디스크 여유(14 GiB)가 없어 받지 않았고 sha256만 남겼다. 회수 뒤 인스턴스를 삭제하고 목록이 빈 것을 확인했다. 남은 크레딧 $5.99.
- 결과: P1 B−A −0.0106, 95% CI [−0.0202, −0.0007], 개선 미검출. 보조 지표, probe, 원인 분석은 `docs/results.md`.
