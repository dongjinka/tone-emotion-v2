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
- RAVDESS zero-shot 평가 스크립트 추가 (`scripts/build_ravdess_list.py`, `scripts/build_ravdess_cache.py`, `scripts/eval_ravdess.py`, design.md 13.2절 E2). 학습 없이 best.pt 30개를 CPU에서 평가하며 판정과 선택에 쓰지 않는다. 평가 목록 1,056개(calm, surprised 제외, strong 576개, 4.5초에서 잘리는 clip 26개). 48 kHz 원본은 scipy `resample_poly`(1/3)로 16 kHz로 바꾸고 int16로 반올림한다(MELD는 ffmpeg로 뽑았지만 이 Mac에 ffmpeg가 없다). 목록 sha256 `bea03ca0e8be`, 캐시 data sha256 `0123f13afa2a`. `src/`, `configs/`는 바꾸지 않았다.
- 추가 실험 E1 구현 (design.md 13.1절, 아직 실행 전). 평가 문장 IOM, IWW, TSI(1,492개)를 `Manifest.clips_of` 한 곳에서 빼고 Dataset, sampler, 정규화 통계, 학습 Data에서 다시 확인한다. `configs/e1_p1.yaml`(sha256 `19f6a78ecab1`), `manifests/batch_plans_e1/` 30개(fold마다 153 step, 6x4 batch), `outputs/stage1/e1/norm_stats.{json,csv}`, `scripts/run_pair.py`와 `scripts/run_final_cv.py`의 `--models A`, `--shard K/N`, 원격 작업 `e1`(`scripts/e1/remote_e1.sh`, GPU마다 조각 하나), 평가 `scripts/eval_e1.py`, 테스트 `tests/test_e1.py`. e1 절이 없는 v2 설정에서는 v2 설정, plan, 통계 파일이 그대로이고 기존 테스트가 통과한다. 화자 1077은 9문장만으로 감정 3개(A, D, N)라 6x4 batch에 뽑히지 못해 fold 0~3의 plan에서 한 번도 뽑히지 않지만 정의대로 seen에 들어간다 (평가 JSON에 참고로 남긴다).
- E2 실행: 커밋 `c2ed897`을 별도 worktree에서 Mac CPU로 돌렸다(P1, P2 각 약 21분). E1 실행: 커밋 `fb9ad28`, vast.ai 인스턴스 65429456(체코, RTX 3090 2개, $0.377/h). 인스턴스를 만들 때 TONE_CONTAINER_IMAGE를 넣지 않아 setup이 한 번 멈췄고, 이미지 digest가 같은 것을 확인한 뒤 환경변수만 더했다. 15회 complete, 평가 뒤 결과를 받아 sha256을 대조하고 인스턴스를 삭제했다. 남은 크레딧 $5.19. 결과는 `docs/results.md` 8절.
