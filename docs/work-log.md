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
- 점수 수준 사후 진단 (`docs/results.md` 9절). 기존 예측 파일 분석과 `scripts/diag_level_shift.py`(모델 A P1 best.pt 15개, Mac CPU 1스레드 추론, 66분)로 RAVDESS와 MELD 입력 레벨을 맞춘 진단을 했다. orig 재현은 RAVDESS 차이 0, MELD 6.6e-5(GPU와 CPU 차이로 거의 동점인 예측 15개가 다름). 산출물은 `../vast_backups/v2_final_65326566_20261212/why_low/`. 여기서 고른 것은 없다.

## 2026-12-13
- E3 실행: vast.ai 인스턴스 65511058(Nevada, RTX 3090 2개, 디스크 80 GB, $0.403/h). 커밋 `1c0ac9b`로 setup(약 7분)과 E3-L 5쌍을 돌려 10회 complete, 게이트 `e3_l_gate.json`.
- E3-W 첫 시도(같은 커밋)는 fold 0 쌍의 A와 B가 첫 step 전에 종료 코드 1로 끝났다. 원인은 transformers의 Hub 커널 기본 사용이며 오프라인이라 커널을 받지 못했다 (design.md 14.6). 학습 step은 없었다. 사용자 승인으로 로더에 `use_kernels=False`를 넣었고(`54b6492`), 실패한 실행 폴더는 지우지 않고 인스턴스에서 `/workspace/runs/e3_w_failed_kernels`로 이름을 바꿔 보존했다. E3-W와 E3-T는 새 커밋으로 fold 0부터 돌리고, E3-L은 원래 커밋 폴더에서 평가한다.
- 학습 곡선 보기: Mac에서 1분마다 실행별 `train_log.csv`를 받아 TensorBoard로 띄웠다. 저장소 밖 임시 폴더이며 보기만 하고 판정과 선택에 쓰지 않는다.
- E3-W 재실행(`3c91a3a`, 20:59~22:30 UTC)과 E3-T(22:30~02:16 UTC) 모두 10회 complete, 게이트 `e3_w_gate.json`, `e3_t_gate.json`. step 시간은 E3-W 약 0.22초, E3-T 약 0.59초, GPU 메모리는 약 11.6 GB, 18.0 GB였다.
- 평가 캐시 업로드: E3-T용 MELD fbank(306 MB)가 ssh 연결 끊김으로 세 번 실패해 이어받기(`rsync --partial`)로 올렸고 양쪽 sha256을 대조했다.
- E3-L 평가: CREMA-D 예측과 지표는 `eval_e3.sh`로 끝났지만 RAVDESS 단계가 출처 검사에서 멈췄다. RAVDESS log-mel 캐시(E2 때 만든 것)의 `src/config.py:feature_config` 소스 해시가 학습 커밋과 달랐다. E3-T 병합이 이 함수에 AST 분기를 더했기 때문이며 log-mel 입력에서 돌려주는 값은 같다. 사용자 승인으로 Mac에서 현재 코드로 캐시를 새 폴더(`outputs/cache/ravdess_logmel_3c91a3a`)에 다시 만들었다. `logmel.npy`와 `index.csv`가 예전 캐시와 바이트 단위로 같고 `meta.json`의 함수 해시만 다르며, 그 해시는 학습 커밋 `1c0ac9b`와 같다. 인스턴스의 `/workspace/inputs/ravdess_logmel_3c91a3a`에 놓고 세 파일의 sha256을 대조한 뒤, `repo_1c0ac9ba5cd4`에서 `scripts/eval_ravdess.py`를 `eval_e3.sh` 밖에서 직접 돌렸다(로그 `/workspace/logs/eval_ravdess_e3_l_manual.log`, 내보내기 zip 없음).
- 크레딧 소진: 체크포인트 회수 방식을 묻는 동안 크레딧이 $0이 되어 인스턴스가 약 3시간 반 정지됐다(디스크는 유지). 사용자가 충전한 뒤 08:09 UTC에 재시작했다. 이 사이 학습이나 평가가 끊긴 실행은 없다. 앞으로는 비용이 나가는 동안 답을 기다리며 작업을 세우지 않는다.
- E3-T 평가(`eval_e3.sh e3_t`)와 E3-W 평가는 종료 코드 0. 결과는 results.md 10절.
- 회수: `fetch_results.sh`로 `/workspace/{runs,export,logs}`를 `../vast_backups/e3_65511058_20261213_full/`에 받았다. 파일 403개(36 GB, 체크포인트와 export zip 포함), sha256 목록이 인스턴스와 같다. 먼저 받아 둔 체크포인트 없는 부분 사본은 전체 사본과 파일 단위로 같음을 확인하고 지웠다.
- 인스턴스 65511058은 회수 대조 뒤 09:18 UTC에 삭제했고 `vastai show instances`로 인스턴스 0개를 확인했다. E3 전체 비용은 약 $5.8(남은 크레딧 $4.31).
