# 실행 절차

모든 로컬 명령은 저장소 루트에서 `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run`을 앞에 붙여 실행한다. 단계와 통과 조건은 `docs/design.md` 10절이다.

## 로컬 점검 (단계 0~2)
1. `uv sync --frozen`
2. 캐시 위치: `export LOGMEL_CACHE_DIR=<CREMA-D 캐시>`, 평가 테스트에는 `MELD_LOGMEL_CACHE_DIR=<MELD 캐시>`
3. `python scripts/validate_data.py` (검증 모드만. `--write`는 쓰지 않는다)
4. `python scripts/build_manifest.py`
5. `python scripts/build_soft_labels.py` (검증. 파일이 없을 때만 `--write`)
6. `python scripts/build_batch_plans.py`
7. `python scripts/check_stage1_inputs.py`
8. `pytest -q`
9. smoke 4회: `python -m src.train --fold 0 --seed 2026 --model {A|B} --config configs/v2_{p1|p2}.yaml --smoke-steps 2 --no-pretrained --device cpu --run-group smoke_{p1|p2} --runs-dir <저장소 밖 폴더>`
10. `python scripts/preflight.py --config configs/v2_p1.yaml --runs-dir <임시> --out <임시>/preflight.json`

## vast.ai 실행 (단계 3~5)
`<ssh 대상>`은 `"ssh -p PORT root@HOST"`다. 인스턴스 쪽 명령은 `/workspace/repo_<커밋 12자리>/`에서 실행한다.

| 순서 | 위치 | 명령 | 내용 |
|---|---|---|---|
| 1 | Mac | `scripts/remote/push_code.sh "<ssh 대상>" <커밋>` | git bundle로 코드를 올린다. 토큰을 쓰지 않는다 |
| 2 | Mac | `scripts/remote/push_inputs.sh "<ssh 대상>"` | CREMA-D 캐시를 올리고 양쪽 sha256 대조. MELD는 올리지 않는다 |
| 3 | 인스턴스 | `bash scripts/remote/setup.sh` | 패키지, uv sync, 가중치(ResNet18, E3) 받기와 대조, GPU 확인, 환경 기록 |
| 4 | 인스턴스 | `bash scripts/remote/launch.sh pilot` | pytest, preflight, P1 fold 0 seed 2026 A와 B 20 epoch, 체크포인트 재평가, 보고서 |
| 5 | 인스턴스 | `bash scripts/remote/launch.sh final_p1`, 끝나면 `final_p2` | 조건마다 15쌍. P2는 같은 커밋의 P1 게이트가 통과여야 시작 |
| 6 | Mac | `scripts/remote/push_meld.sh "<ssh 대상>"` | 두 게이트가 통과일 때만 MELD 캐시를 올린다 |
| 7 | 인스턴스 | `bash scripts/remote/launch.sh evaluate` | 조건별 test 예측과 지표, MELD |
| 8 | Mac | `scripts/remote/fetch_results.sh "<ssh 대상>" <저장소 밖 폴더>` | 결과를 가져와 sha256 대조 |

- 보조 지표(Mac, 8 다음): `docs/design.md` 8절의 CREMA-D 하위 화자와 투표 분포 적합은 `src/evaluate.py`에 없어 가져온 `oof_predictions.csv`에서 사후 계산한다. `--out` 파일이 이미 있으면 쓰지 않는다.
  - P1: `python scripts/aux_metrics.py --oof <저장소 밖 폴더>/runs/final_p1/evaluation/oof_predictions.csv --config configs/v2_p1.yaml --out <저장소 밖 폴더>/aux/aux_metrics_p1.json`
  - P2: `python scripts/aux_metrics.py --oof <저장소 밖 폴더>/runs/final_p2/evaluation/oof_predictions.csv --config configs/v2_p2.yaml --out <저장소 밖 폴더>/aux/aux_metrics_p2.json`
- 화자 ID probe 진단(인스턴스, 7 다음, 인스턴스를 지우기 전. `docs/design.md` 7절, 판정과 선택에 쓰지 않는다): test 평가가 끝난 run group에만 돈다 (`evaluation/predictions_meta.json`의 best.pt sha256이 지금 파일과 같아야 한다). 학습 커밋 폴더에는 이 스크립트가 없으므로 스크립트가 든 커밋을 새 폴더에 올려 돌린다. 그 커밋의 `src/`, `configs/`가 학습 커밋과 다르면 멈춘다. `setup.sh`는 MELD 캐시가 있으면 멈추므로 쓰지 않는다. RTX 3090 하나로 run group마다 1~2분쯤 걸린다.
  1. Mac: `scripts/remote/push_code.sh "<ssh 대상>" <probe 커밋>`
  2. 인스턴스: `cd /workspace/repo_<probe 커밋 12자리> && export PATH=/workspace/tools/uv-0.13.13:$PATH && uv sync --frozen --python 3.12.14`
  3. 인스턴스, 같은 폴더에서 조건마다 (출력 JSON이나 옆의 `<이름>_runs.csv`가 이미 있으면 쓰지 않는다):
     - P1: `LOGMEL_CACHE_DIR=/workspace/inputs/logmel OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run --frozen python scripts/speaker_probe.py --runs-dir /workspace/runs --run-group final_p1 --config configs/v2_p1.yaml --device cuda:0 --out /workspace/probe/speaker_probe_p1.json`
     - P2: `LOGMEL_CACHE_DIR=/workspace/inputs/logmel OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run --frozen python scripts/speaker_probe.py --runs-dir /workspace/runs --run-group final_p2 --config configs/v2_p2.yaml --device cuda:0 --out /workspace/probe/speaker_probe_p2.json`
  4. Mac: `fetch_results.sh`는 `/workspace/probe`를 가져오지 않으므로 따로 가져온다: `rsync -a -e "ssh -p PORT" root@HOST:/workspace/probe/ <저장소 밖 폴더>/probe/`. JSON의 `runs_csv.sha256`으로 CSV를 대조한다.

- 상태 확인(읽기만): `scripts/remote/status.sh "<ssh 대상>"`. 끝난 export만 가져오기: `scripts/remote/pull_exports.sh "<ssh 대상>" <저장소 밖 폴더> [--watch 초]`.
- 학습 스크립트는 인스턴스에 MELD 캐시가 있으면 시작하지 않는다. 기존 실행 폴더와 로그는 덮어쓰지 않는다.
- `scripts/validate_data.py --write`는 v1 분할 파일이 없어 쓰지 못한다. 검증 모드로만 쓴다.
- RAVDESS zero-shot 평가(Mac, CPU, 학습 없음. `docs/design.md` 13.2절 E2, 탐색 결과이며 판정과 선택에 쓰지 않는다): test 평가가 끝난 run group에만 돈다 (`check_runs_complete` 통과, `evaluation/predictions_meta.json`의 best.pt sha256이 지금 파일과 같아야 한다. last.pt는 없어도 된다). 모델, 입력, 추론, 지표 함수의 소스가 학습 커밋과 다르면 멈춘다. CREMA-D test 예측과 MELD는 읽지 않는다.
  1. 목록: `python scripts/build_ravdess_list.py` (검증만. 파일이 없을 때만 `--write`로 만든다). `manifests/ravdess_eval_list.csv` 1,056개(calm, surprised 제외), strong 576개.
  2. 캐시: `python scripts/build_ravdess_cache.py` (`outputs/cache/ravdess_logmel/`, `RAVDESS_LOGMEL_CACHE_DIR`로 바꾼다. 있으면 쓰지 않는다. 3초쯤).
  3. 평가 (조건마다. 출력 JSON이나 옆의 `<이름>_predictions.csv`, `<이름>_by_model.csv`, `<이름>_summary.csv` 가운데 하나라도 있으면 쓰지 않는다. `--out`이 없으면 아무것도 쓰지 않는다. `--smoke`는 첫 실행 하나만 예측해 시간을 잰다). CPU 스레드 1개로 모델 하나에 40초쯤, run group마다 21분쯤 걸린다.
     - P1: `LOGMEL_CACHE_DIR=<CREMA-D 캐시> OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run python scripts/eval_ravdess.py --runs-dir <저장소 밖 폴더>/runs --run-group final_p1 --config configs/v2_p1.yaml --device cpu --out <저장소 밖 폴더>/ravdess/ravdess_p1.json`
     - P2: `LOGMEL_CACHE_DIR=<CREMA-D 캐시> OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run python scripts/eval_ravdess.py --runs-dir <저장소 밖 폴더>/runs --run-group final_p2 --config configs/v2_p2.yaml --device cpu --out <저장소 밖 폴더>/ravdess/ravdess_p2.json`

## 추가 실험 E1 (`docs/design.md` 13.1절. 모델 A만 15회, 판정과 선택에 쓰지 않는다)
평가 문장(sentence_code 12개를 정렬한 위치 2, 6, 10: IOM, IWW, TSI, 1,492개)은 `Manifest.clips_of`가 train, val, batch plan, 정규화 통계에서 뺀다 (나머지 5,291개). 설정 `configs/e1_p1.yaml`은 `v2_p1.yaml`과 e1 절, `sampler.batch_plans_dir`(`manifests/batch_plans_e1`), `cache.stage1_dir`(`outputs/stage1/e1`)만 다르다. e1 절이 없는 설정(v2)의 동작은 그대로다. 입력 `manifests/batch_plans_e1/`(30개)와 `outputs/stage1/e1/norm_stats.{json,csv}`는 커밋에 넣어 `push_code.sh`로 올린다.

Mac 준비 (이미 있으면 검증만 한다. 스레드 1개):
1. `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run python scripts/build_batch_plans.py --config configs/e1_p1.yaml` (30개 PASS. 없을 때만 `--write`)
2. `LOGMEL_CACHE_DIR=<CREMA-D 캐시> OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run python scripts/compute_norm_stats.py --config configs/e1_p1.yaml` ("이미 같은 내용")
3. smoke: `LOGMEL_CACHE_DIR=<CREMA-D 캐시> OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run python -m src.train --fold 0 --seed 2026 --model A --config configs/e1_p1.yaml --smoke-steps 2 --no-pretrained --device cpu --run-group smoke_e1 --runs-dir <저장소 밖 폴더>` (`--model B`는 e1.models 밖이라 거부한다)
4. `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run pytest -q tests/test_e1.py`, 그 뒤 코드, 설정, plan, 통계를 커밋한다.

| 순서 | 위치 | 명령 | 내용 |
|---|---|---|---|
| 1 | Mac | `scripts/remote/push_code.sh "<ssh 대상>" <커밋>` | E1 입력이 든 커밋을 올린다 |
| 2 | Mac | `scripts/remote/push_inputs.sh "<ssh 대상>"` | CREMA-D 캐시 (v2와 같다). MELD, RAVDESS는 올리지 않는다 |
| 3 | 인스턴스 | `bash scripts/remote/setup.sh` | v2와 같다 |
| 4 | 인스턴스 | `bash scripts/remote/launch.sh e1` | `scripts/e1/remote_e1.sh`: preflight(`--config configs/e1_p1.yaml`), pytest, dry-run, GPU마다 조각 하나(`run_final_cv.py --models A --shard 1/2 --devices cuda:0`, `--shard 2/2 --devices cuda:1`), 합치기(학습 없이 15회 판정과 export), 게이트 `/workspace/logs/e1_p1_gate.json`. run group `e1_p1`, 실행 폴더 `/workspace/runs/e1_p1/`. 한 조각에 실패 기록이 생기면 다른 조각은 다음 실행을 시작하지 않는다. 다시 돌리면 끝난 실행은 건너뛰고 끊긴 실행은 이어 간다 |
| 5 | Mac | `scripts/remote/status.sh "<ssh 대상>"` | "추가 실험 E1" 절에 조각별, 합친 상태 파일과 게이트 |
| 6 | 인스턴스 | 아래 평가 명령 (`--device cuda:0`) | 게이트 뒤. `/workspace/logs/e1_eval/`에 쓰면 7에서 함께 가져온다 |
| 7 | Mac | `scripts/remote/fetch_results.sh "<ssh 대상>" <저장소 밖 폴더>` | runs(best.pt, last.pt 포함 약 2 GB), export, logs |

평가 (`scripts/eval_e1.py`. 출력 JSON이나 옆의 `<이름>_predictions.csv`, `<이름>_metrics.csv` 가운데 하나라도 있으면 쓰지 않는다. 15회가 모두 complete가 아니거나 지금 `src/`, `configs/`가 학습 커밋과 다르면 멈춘다. last.pt는 없어도 된다):
- 인스턴스 (`/workspace/repo_<커밋 12자리>/`에서): `export PATH=/workspace/tools/uv-0.13.13:$PATH && LOGMEL_CACHE_DIR=/workspace/inputs/logmel OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run --frozen python scripts/eval_e1.py --runs-dir /workspace/runs --run-group e1_p1 --config configs/e1_p1.yaml --device cuda:0 --out /workspace/logs/e1_eval/e1_p1.json`
- Mac (7 뒤, 같은 커밋에서): `LOGMEL_CACHE_DIR=<CREMA-D 캐시> OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run python scripts/eval_e1.py --runs-dir <저장소 밖 폴더>/runs --run-group e1_p1 --config configs/e1_p1.yaml --device cpu --out <저장소 밖 폴더>/e1_eval_cpu/e1_p1.json`. CPU 스레드 1개로 clip 약 2만 개를 예측하며 10분 안팎으로 어림한다. GPU 결과와 바이트 단위로 같지 않을 수 있다 (같은 장치에서만 같다).
- 출력: seen(fold의 train 화자)과 unseen(test 화자) 평가 문장의 pooled Macro-F1, UAR, accuracy, seed 평균, 불이익 seen 빼기 unseen과 화자 cluster bootstrap 95% CI(10,000회, seed 2026, 한 표본을 두 집합과 모든 seed에 함께 쓴다), 클래스별 F1. 크기는 v2 P1 OOF Macro-F1의 B 빼기 A(`docs/results.md`)와 나란히 보고한다.

## 추가 실험 E3 사전학습 가중치 (`docs/design.md` 14.3절, 14.4절)
WavLM(`wavlm_base_plus`)과 AST(`ast_audioset`)의 저장소, revision, 파일마다 크기와 sha256은 `src/pretrained_hf.py`에 고정했다. 받는 곳은 환경변수 `HF_WEIGHTS_DIR`, 없으면 `outputs/weights/<키>/`(커밋하지 않는다)다. 학습 코드는 `load_pretrained`로 이 폴더의 모든 파일을 대조한 뒤 `local_files_only=True`로만 읽고 네트워크를 쓰지 않는다.
- 받기와 대조: `python scripts/fetch_weights.py`. 없는 파일만 받는다(두 모델 약 724 MB). 이미 있는 파일은 덮어쓰지 않고 대조만 하며 다르면 멈춘다.
- 대조만: `python scripts/fetch_weights.py --check [--only <키>]`. 없거나 다르거나 고정하지 않은 파일이 폴더에 있으면 종료 코드 1.
- 인스턴스: `setup.sh`가 `HF_WEIGHTS_DIR=/workspace/inputs/hf_weights`로 받아 대조하고 파일마다 크기와 sha256을 환경 기록의 `hf_weights`에 남긴다.

## 추가 실험 E3 원격 실행 (`docs/design.md` 14절. 탐색 실험)
- 인스턴스: RTX 3090 2개, CUDA 13.2 이상, 디스크 60 GB 이상(세 실험의 실행 폴더가 쌓여 약 51 GB까지 쓴다). 이미지와 `TONE_CONTAINER_IMAGE`는 v2와 같다.
- 캐시는 Mac에서 만들었고 sha256은 `scripts/remote/inputs_e3.sha256`에 있다. 아래 `<v1>`은 `../tone-emotion/outputs/cache`, `<v2>`는 이 저장소의 `outputs/cache`다.
- 학습 중에는 MELD와 RAVDESS 캐시가 인스턴스에 없어야 한다. 세 실험의 게이트가 모두 생긴 뒤에만 올리고, 그 뒤에 평가한다.

1. (Mac) `scripts/remote/push_code.sh "<ssh 대상>" <커밋>`
2. (Mac) 학습 캐시: `LOGMEL_CACHE_DIR=<v1>/logmel CREMA_WAVE_CACHE_DIR=<v2>/crema_wave AST_FBANK_CACHE_DIR=<v2>/ast_fbank scripts/remote/push_inputs.sh "<ssh 대상>" e3`
3. (인스턴스) `bash scripts/remote/setup.sh`. HF 가중치도 받아 sha256을 대조한다.
4. (인스턴스) `bash scripts/remote/launch.sh e3_l`, 끝나면 `e3_w`, 끝나면 `e3_t`. 실험마다 5쌍(seed 2026)을 돌리고 10회가 모두 끝나면 `/workspace/logs/<실험>_gate.json`을 쓴다. Mac에서는 `status.sh`, `pull_exports.sh --watch`로 본다.
5. (Mac) 평가 캐시: `MELD_LOGMEL_CACHE_DIR=<v1>/meld_logmel RAVDESS_LOGMEL_CACHE_DIR=<v2>/ravdess_logmel MELD_WAVE_CACHE_DIR=<v2>/meld_wave RAVDESS_WAVE_CACHE_DIR=<v2>/ravdess_wave MELD_AST_FBANK_CACHE_DIR=<v2>/meld_ast_fbank RAVDESS_AST_FBANK_CACHE_DIR=<v2>/ravdess_ast_fbank scripts/e3/push_e3_eval.sh "<ssh 대상>" e3_l e3_w e3_t`. 게이트가 하나라도 없으면 올리지 않는다.
6. (인스턴스) `launch.sh eval_e3_l`, `eval_e3_w`, `eval_e3_t`를 차례로. CREMA-D OOF, MELD, RAVDESS 평가를 하고 zip으로 내보낸다.
7. (Mac) `scripts/remote/pull_exports.sh` 또는 `fetch_results.sh`로 가져온다.
