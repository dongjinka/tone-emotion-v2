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
| 3 | 인스턴스 | `bash scripts/remote/setup.sh` | 패키지, uv sync, 가중치 대조, GPU 확인, 환경 기록 |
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
