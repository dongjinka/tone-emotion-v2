"""본 실행 (docs/design.md 10절 단계 4): 한 입력 조건(P1 또는 P2)의 fold x seed 쌍을 순서대로 돌리고 기록으로 상태를 판정한다.

기준: docs/design.md 5절(seed 3개, 조건마다 30개 실행), 10절(P1 30개 뒤 P2 30개). 조건 하나가 run group 하나다
(final_p1은 configs/v2_p1.yaml, final_p2는 configs/v2_p2.yaml). 15쌍을 한 세션에서 순서대로 돌리고 끝난 쌍은 건너뛴다.
한 쌍의 시간 상한은 설정의 stage4.pair_timeout_seconds다. 한 쌍이라도 실패하거나 시간을 넘으면 남은 쌍을 돌리지 않고
멈춘다. 결과를 보고 다시 돌리지 않는다. 세션이 끊긴 쌍만 같은 식별 정보로 이어 간다.
학습은 scripts/run_pair.py(A와 B를 같은 인자로 두 GPU에서 함께), 확인은 scripts/verify_checkpoint.py(best.pt로 val을 다시
평가해 기록과 대조)를 하위 프로세스로 부른다. 이 스크립트는 val과 test 지표 값을 읽지 않고 아무것도 고르지 않는다.
A와 B에 다른 값을 주는 인자는 없다 (run_pair.py가 두 명령을 --model과 --device만 다르게 만든다).

순서: training.seeds의 seed마다 fold 0 ~ data.n_folds-1 (seed 하나의 5 fold가 먼저 모두 끝나게).

쌍의 상태 (기록으로만 판정한다. 파일을 고치지 않는다)
  failed        다음 기록 가운데 하나가 있다. A나 B의 failure.json, final_cv_failures/의 이 쌍 실패 기록, pair_logs의 이 쌍
                pair_result.json 가운데 학습(train, resume)의 종료 코드가 1(대조 불일치)이나 3(프로세스 실패, 시간 초과),
                지금 best.pt에 대한 verify 결과 fail, 두 실행이 끝까지 갔는데 src.train.check_pair가 어긋남을 낸 경우.
  not_started   두 실행 폴더에 기록이 없다 (없거나 smoke/만 있다).
  complete      두 실행 모두 run_meta.json 마지막 세션이 completed나 nothing_to_do로 epoch training.epochs까지 끝났고,
                src.train.check_records가 epoch 1~끝을 확인하고, config.yaml 사본과 식별 정보의 설정 sha256이 지금 설정 파일과
                같고, best.pt가 있으며, verify 결과 가운데 지금 best.pt(sha256)에 대한 pass가 있고(그 결과의 last epoch가 끝
                epoch), src.train.check_pair가 어긋남이 없다.
  needs_verify  학습 기록은 complete와 같은데 지금 best.pt에 대한 verify pass가 없다. verify_checkpoint.py만 돌린다.
  interrupted   두 실행 모두 src.train.check_out_dir(resume)를 통과한다 (failure.json이 없고 last.pt, run_meta.json,
                config.yaml이 있다). run_pair.py --resume으로 이어 간다.
  blocked       그 밖의 경우 (한쪽만 기록이 있다, 기록은 있는데 last.pt가 없다, 기록을 읽을 수 없다 등). 사람이 확인한다.
complete가 아닌 쌍의 판정 근거는 상태 파일의 reasons에 남는다.

멈춤 규칙. 계속 돌리는 인자는 없다.
  시작할 때 failed인 쌍이 하나라도 있으면 아무것도 돌리지 않고 종료 코드 3. blocked가 있거나 환경 대조에서 어긋나면 2.
  쌍을 돌리다 run_pair.py가 0, 2, 130이 아닌 코드로 끝나거나(시간 초과, 유한하지 않은 값, 한쪽만
  실패, 대조 불일치 포함), verify가 fail이거나, 돌린 뒤에도 complete가 아니거나, 환경 대조가 어긋나면 그 쌍의 실패 기록을
  final_cv_failures/에 새로 쓰고 남은 쌍을 돌리지 않고 종료 코드 3. 실패 기록은 지우거나 고치지 않으며 다시 실행해도 그
  쌍과 전체를 다시 돌리지 않는다.
  run_pair.py가 2(시작 전 검사, 학습 프로세스를 띄우지 않음)나 verify가 2(확인을 시작하지 못함)로 끝나면 실패 기록 없이
  종료 코드 2로 멈춘다. Ctrl-C면 하위 프로세스를 끝내고 종료 코드 130 (그 쌍은 다음 실행에서 interrupted로 이어 간다).
한 쌍의 시간 상한은 설정의 stage4.pair_timeout_seconds를 읽어 run_pair.py --timeout-seconds로 넘긴다. 값이 없거나 0보다 큰
유한한 수가 아니면 시작하지 않는다 (명령행으로 바꾸는 인자는 없다).
쌍을 시작하기 전 실행 기록 위치와 내보내기 위치에 남아 있어야 하는 공간은 설정의 stage4.min_free_bytes(양의 정수, 바이트)다.
키가 없으면 MIN_FREE_BYTES(2 GiB, v2 값)를 쓴다. 키가 있는데 양의 정수가 아니면 시작하지 않는다. 내보내기 zip을 쓸 때는 그
4분의 1을 남긴다. 운영 값이며 학습 결과에는 영향이 없다 (E3-W, E3-T는 체크포인트가 커서 4 GiB).

환경 대조 (상태 파일의 environment). 그룹의 모든 실행 기록(가져올 기록 포함)과 지금 환경에서
  패키지 버전(python, torch, torchvision, numpy, cuda, cudnn, transformers, safetensors. src.train.check_pair와 같은 항목.
  transformers와 safetensors는 E3부터 기록해 대조하는 기록 가운데 하나라도 키가 있을 때만 본다)이 세션마다 모두 같고,
  코드 커밋이 하나이고 unknown이나 커밋되지 않은 변경(dirty)이 없고, 설정 sha256이 하나이고,
  식별 정보 가운데 fold와 seed에 매이지 않는 항목(전처리 설정, manifest, soft label, 캐시 데이터, 사전학습 여부와 가중치,
  장치 종류)이 하나씩이고, 같은 fold의 실행끼리 fold 파일, train과 val clip 목록, 정규화 통계가 같고, 지금 캐시의 data_sha256이
  기록과 같은지 본다. 다르면 아무것도 돌리지 않는다 (가져오기 중이면 아무것도 복사하지 않는다). 쌍을 돌린 뒤에도 다시 본다.
  같은 커밋이어야 하므로 run_pair.py --allow-commit-change는 쓰지 않는다.
  장치 이름(세션의 device.name, src.train.device_info. 예: GPU 종류)도 모든 세션에서 하나여야 하고, 지금 --devices 두 장치의
  이름(알 수 있을 때. dry-run에서 CUDA가 없으면 뺀다)도 서로 같고 기록과 같아야 한다.
  외부 기록(세션의 external, --record) 가운데 COMPARED_RECORDS(container_image: 학습 컨테이너 이미지 참조)는 모든 세션과
  이번 실행의 --record에서 값이 하나여야 한다 (어느 세션에는 있고 어느 세션에는 없어도 어긋남). --require-record KEY를 주면
  그 키는 모든 세션과 이번 실행의 --record에 비지 않은 값으로 있어야 한다 (원격 실행 스크립트가 container_image에 쓴다.
  이번 실행의 --record에 없으면 시작하지 않는다).

가져오기 (--import-from, 여러 번 줄 수 있다). 다른 인스턴스에서 가져온 기록처럼 읽기 전용인 위치에서 RUNS_DIR로 복사한 뒤 이어 간다.
  출처: 이 스크립트가 만든 내보내기 zip(맨 위에 final_cv_export_manifest.json), 그 zip을 푼 폴더(같은 manifest가 있는
  폴더), 실행 기록 폴더(출처 아래 어딘가의 <run group>/). 폴더를 주면 그 아래에서 셋을 모두 찾는다.
  가져오는 파일은 <run group>/ 아래 파일뿐이다. 상태 파일, 가져오기 기록, 쓰다 만 임시 파일은 가져오지 않는다.
  manifest가 있는 출처는 복사하기 전에 모든 파일을 manifest의 sha256, 크기와 대조한다. 덮어쓰지 않는다: 같은 경로에 내용이
  다른 파일이 출처끼리 있거나 RUNS_DIR에 이미 있거나 대조가 어긋나면 아무것도 복사하지 않고 종료 코드 2. 다만 이 세션에서
  전에 가져온 바로 그 파일(final_cv_imports/의 기록)이 그 뒤 이 세션의 resume으로 바뀐 경우는 건너뛴다 (같은 작업을 다시
  실행할 때). 복사는 임시 이름(.importing)에 쓰고 sha256을 확인한 뒤 이름을 바꾼다. 가져온 파일 목록은
  final_cv_imports/import_<UTC>.json에 남긴다.
  세션이 끊긴 쌍의 last.pt는 zip에 없다. 이전 RUNS_DIR가 남았으면 그 runs 폴더를 함께 주어 last.pt에서 이어 간다.
  runs 폴더가 없으면 그 쌍은 기록이 없으므로 not_started로 처음부터 돈다.
  가져온 기록도 위 환경 대조와 src.train의 resume 검사(식별 정보, 커밋, 설정 사본 등)를 똑같이 받는다.

내보내기 (--export-dir). 쌍 하나가 complete나 failed가 될 때마다(시작할 때와 멈출 때도) 아직 내보내지 않은 쌍을
  final_cv_<run group>_fold{f}_seed{s}_<상태>.zip으로 묶는다. 이름이 같은 zip이 이미 있으면 다시 만들지 않는다
  (complete와 failed는 바뀌지 않는 상태다). 묶는 파일은 그 쌍의 두 실행 폴더, pair_logs, 실패 기록이고 맨 위에 manifest(파일별
  크기와 sha256, 뺀 파일과 이유, 쌍의 판정)를 넣는다. best.pt는 항상 넣는다 (평가가 쓴다). last.pt는 complete 쌍에서 뺀다
  (resume하지 않고 평가도 쓰지 않는다). failed 쌍의 last.pt는 원인 확인용으로 넣는다. interrupted 쌍은 내보내지 않는다
  (진행 중인 쌍의 내보내기는 상태가 바뀌어 출처끼리 충돌하므로. 같은 세션에서는 RUNS_DIR의 last.pt로 이어 간다).
  zip은 임시 이름(.partial)에 다 쓴 뒤 이름을 바꾼다. 파일을 지우는 동작은 없다.

상태 파일 <runs dir>/<run group>/final_cv_status.json (실행마다 기록에서 다시 만든다. --dry-run이면 쓰지 않는다).
  계획, 쌍별 상태와 근거, 환경 대조, 이번 실행의 동작(명령, 종료 코드, 시간), 가져오기와 내보내기, 멈춘 이유와 쌍,
  all_complete(15쌍이 모두 complete일 때만 true. 그 전에는 그 조건의 평가를 시작하지 않는다).

종료 코드
  0    모든 쌍이 complete다 (--dry-run이면 시작 전 검사에서 멈출 이유가 없다)
  2    실패 기록 없이 멈췄다: 설정(stage4.pair_timeout_seconds), 인자, 장치, 환경 대조, 가져오기 충돌, blocked 쌍, 디스크
       여유, run_pair.py 시작 전 검사, verify 시작 불가, 내보내기 실패
  3    실패한 쌍이 있어 멈췄다 (이번 실행에서 생겼거나 이미 기록이 있다). 상태 파일의 stop에 쌍과 이유가 있다
  130  Ctrl-C

모델 A만과 조각 (추가 실험 E1, docs/design.md 13.1). 기본(--models AB, 조각 없음)의 동작은 위와 같다.
  --models A    한 단위가 (fold, seed)의 모델 A 실행 하나다. run_pair.py --models A로 학습하고 --devices의 장치 하나에서 돈다.
                판정은 위와 같되 B가 없고 src.train.check_pair(짝 대조)를 하지 않는다. 설정에 e1.models가 있으면 그 밖의
                모델은 받지 않는다. 내보내기 zip, 실패 기록, 상태 파일의 이름과 형식은 같다.
  --shard K/N   계획(seed마다 fold)의 K번째부터 N개 간격의 단위만 돈다 (K는 1부터). 두 GPU에 단위를 하나씩 나눠 두 프로세스를
                함께 돌릴 때 쓴다 (scripts/e1/remote_e1.sh). 상태 파일은 final_cv_status_shard<K>of<N>.json이다. 환경 대조와
                계획 밖 폴더 검사는 전체 계획으로 하고, 다른 조각의 단위에 실패 기록이 생기면 다음 단위를 시작하지 않고 종료
                코드 3으로 멈춘다. 조각과 --import-from은 함께 쓰지 않는다. 모든 조각이 끝난 뒤 조각 없이 한 번 더 돌리면 전체
                단위를 판정해 final_cv_status.json을 쓴다 (모두 complete면 아무것도 돌리지 않고 종료 코드 0).

사용법 (저장소 루트에서)
  python scripts/run_final_cv.py --run-group final_p1 --config configs/v2_p1.yaml --dry-run
  python scripts/run_final_cv.py --run-group final_p1 --config configs/v2_p1.yaml --export-dir /workspace/export/final_p1 \\
      --record container_image=<이미지 참조> --require-record container_image   (scripts/remote/final_cv.sh p1)
  python scripts/run_final_cv.py --run-group e1_p1 --config configs/e1_p1.yaml --models A --devices cuda:0 --shard 1/2 \
      --export-dir /workspace/export --record container_image=<이미지 참조> --require-record container_image
      (scripts/e1/remote_e1.sh. 두 번째 조각은 --devices cuda:1 --shard 2/2)
"""
import argparse
import csv
import hashlib
import json
import math
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import threading
import time
import zipfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

import torch  # noqa: E402

import run_pair as RP  # noqa: E402
import src.train as T  # noqa: E402
import verify_checkpoint as VC  # noqa: E402
from src.config import DEFAULT_CONFIG, cache_dir, json_bytes, sha256_bytes, sha256_file  # noqa: E402

MODELS = RP.MODELS
STATUS_FILE = "final_cv_status.json"
SHARD_STATUS_FILE = "final_cv_status_shard{}of{}.json"  # --shard K/N의 상태 파일
FAILURE_DIR = "final_cv_failures"
IMPORT_LEDGER_DIR = "final_cv_imports"
EXPORT_MANIFEST = "final_cv_export_manifest.json"
EXPORT_FORMAT = "tone_emotion_final_cv_export_v1"
PACKAGE_KEYS = T.PACKAGE_KEYS  # src.train.check_pair가 대조하는 항목 (transformers, safetensors는 기록에 있을 때만)
COMPLETE_END = ("completed", "nothing_to_do")  # src.train.END_STATUS_SAME과 같은 뜻 (끝까지 간 실행)
SHARED_IDENTITY_KEYS = ("config_sha256", "feature_config_sha256", "manifest_sha256", "cache_data_sha256",
                        "soft_labels_sha256", "pretrained", "pretrained_weights_sha256", "device_type")
FOLD_IDENTITY_KEYS = ("fold_file_sha256", "train_clip_list_sha256", "val_clip_list_sha256", "norm_mean", "norm_std",
                      "norm_stats_clip_list_sha256")
COMPARED_RECORDS = ("container_image",)  # 세션의 external(--record) 가운데 모든 세션에서 하나여야 하는 키
RUN_DIR_RE = re.compile(r"fold(\d+)_seed(\d+)_([AB])")
TEMP_NAME_RE = re.compile(r"(\.tmp\d+|\.importing|\.partial)$")  # src.train의 원자적 쓰기, 이 스크립트의 임시 이름
# 운영 값 (학습 값이 아니다). 한 쌍은 실행 폴더 두 개(Pilot 측정 last.pt 약 128 MB, best.pt 약 43 MB)와 내보내기 zip
# (best.pt 두 개와 로그)로 약 0.45 GB를 쓴다. 쓰는 도중 디스크가 차서 쌍이 실패로 남지 않게 여유를 넉넉히 둔다.
MIN_FREE_BYTES = 2 * 2 ** 30
INTERRUPT_WAIT_SECONDS = 120  # Ctrl-C를 하위 프로세스에 넘긴 뒤 기다리는 시간 (run_pair.py가 두 학습 프로세스를 끝낸다)
EXIT_OK, EXIT_STOPPED, EXIT_PAIR_FAILED, EXIT_INTERRUPTED = 0, 2, 3, 130
COMPLETE, NEEDS_VERIFY, INTERRUPTED, NOT_STARTED, FAILED, BLOCKED = (
    "complete", "needs_verify", "interrupted", "not_started", "failed", "blocked")
STATES = (COMPLETE, NEEDS_VERIFY, INTERRUPTED, NOT_STARTED, FAILED, BLOCKED)


class StartError(RuntimeError):
    """시작 전 검사, 가져오기, 내보내기 문제로 멈춘다 (종료 코드 2). 실패 기록은 쓰지 않는다."""


def build_parser():
    ap = argparse.ArgumentParser(prog="python scripts/run_final_cv.py",
                                 description="본 실행: 한 조건의 fold x seed 쌍을 순서대로 run_pair.py로 돌리고 확인한다")
    ap.add_argument("--run-group", required=True, help="실행 폴더 <runs dir>/<run group>/fold{f}_seed{s}_{A 또는 B}/")
    ap.add_argument("--devices", nargs="+", default=["cuda:0", "cuda:1"], metavar="DEV",
                    help="A와 B의 장치 (기본 cuda:0 cuda:1). 서로 달라야 한다 (A와 B를 함께 돌린다). --models A면 장치 하나")
    ap.add_argument("--models", choices=tuple(RP.MODEL_SETS), default="AB",
                    help="돌릴 모델 (기본 AB: A와 B 쌍. A: 모델 A만, 추가 실험 E1)")
    ap.add_argument("--shard", default=None, metavar="K/N",
                    help="계획의 K번째(1부터)부터 N개 간격의 단위만 돈다 (두 GPU에 나눠 돌릴 때). 상태 파일 이름이 다르다")
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    ap.add_argument("--runs-dir", type=Path, default=None, help="실행 기록 위치 (기본: 환경변수 runs.dir_env, runs.dir)")
    ap.add_argument("--record", action="append", default=[], metavar="KEY=VALUE",
                    help="run_pair.py를 거쳐 src.train의 external 기록으로 넘긴다 (컨테이너 이미지 참조 등)")
    ap.add_argument("--require-record", action="append", default=[], metavar="KEY",
                    help="이 키의 external 기록이 이번 --record와 모든 세션에 비지 않은 값으로 있고 하나여야 한다 "
                         "(예: container_image). 여러 번 쓸 수 있다")
    ap.add_argument("--import-from", action="append", default=[], type=Path, metavar="PATH",
                    help="이전 세션 기록 (내보내기 zip, 그것을 푼 폴더, 실행 기록 폴더). 여러 번 쓸 수 있다")
    ap.add_argument("--export-dir", type=Path, default=None,
                    help="쌍마다 내보내기 zip을 만들 폴더 (run group 폴더 밖. 주지 않으면 내보내지 않는다)")
    ap.add_argument("--dry-run", action="store_true",
                    help="아무것도 실행하거나 복사하거나 쓰지 않고 계획, 상태, 환경 대조, 가져오기 계획만 출력한다")
    return ap


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _stamp():
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def say(msg=""):
    print(f"[final_cv] {msg}" if msg else "[final_cv]", flush=True)


def banner(title, lines):
    """눈에 띄게 출력한다 (환경 불일치, 멈춤)."""
    bar = "!" * 100
    print(bar, flush=True)
    print(f"!!! {title}", flush=True)
    for ln in lines:
        print(f"!!!   - {ln}", flush=True)
    print(bar, flush=True)


def _read_json(path):
    """JSON 파일. 없거나 읽을 수 없으면 None."""
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def write_new_json(out_dir, stem, obj):
    """out_dir/stem.json을 새로 만든다. 있으면 stem_2.json ... (덮어쓰지 않는다)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    data = json_bytes(obj)
    for i in range(1, 10000):
        p = out_dir / (f"{stem}.json" if i == 1 else f"{stem}_{i}.json")
        try:
            with open(p, "xb") as fp:
                fp.write(data)
                fp.flush()
                os.fsync(fp.fileno())
            return p
        except FileExistsError:
            continue
    raise RuntimeError(f"{out_dir}에 새 파일을 만들지 못했다")


# ---------- 설정과 계획 ----------
def pair_timeout(cfg):
    """stage4.pair_timeout_seconds. 없거나 0보다 큰 유한한 수가 아니면 StartError."""
    sect = cfg.get("stage4")
    v = sect.get("pair_timeout_seconds") if isinstance(sect, dict) else None
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v <= 0:
        raise StartError(f"설정의 stage4.pair_timeout_seconds가 없거나 0보다 큰 유한한 수가 아니다 ({v!r}). 시작하지 않는다")
    return v


def min_free_bytes(cfg):
    """stage4.min_free_bytes. 키가 없으면 MIN_FREE_BYTES. 있는데 양의 정수(bool 아님)가 아니면 StartError."""
    sect = cfg.get("stage4")
    if not isinstance(sect, dict) or "min_free_bytes" not in sect:
        return MIN_FREE_BYTES
    v = sect["min_free_bytes"]
    if isinstance(v, bool) or not isinstance(v, int) or v <= 0:
        raise StartError(f"설정의 stage4.min_free_bytes가 양의 정수(바이트)가 아니다 ({v!r}). 시작하지 않는다")
    return v


def build_plan(cfg):
    """[(fold, seed)]. seed마다 fold 0 ~ n_folds-1."""
    return [(f, s) for s in cfg["training"]["seeds"] for f in range(cfg["data"]["n_folds"])]


def parse_shard(text):
    """--shard K/N -> (K, N). 주지 않으면 (1, 1). 1 <= K <= N이 아니면 StartError."""
    if text is None:
        return 1, 1
    m = re.fullmatch(r"(\d+)/(\d+)", text)
    if not m or not 1 <= int(m.group(1)) <= int(m.group(2)):
        raise StartError(f"--shard는 K/N (1 <= K <= N)이다: {text}")
    return int(m.group(1)), int(m.group(2))


def shard_plan(plan, shard):
    """계획에서 조각 (K, N)의 단위 (K번째부터 N개 간격)."""
    k, n = shard
    return plan[k - 1::n]


def check_devices(devices, dry_run, models=MODELS):
    if len(devices) != len(models):
        raise StartError(f"--devices는 모델 {''.join(models)}마다 하나씩 {len(models)}개다 (받은 값 {devices})")
    if len(models) == 2 and devices[0] == devices[1]:
        raise StartError(f"--devices {devices[0]} {devices[1]}: A와 B는 서로 다른 장치에서 함께 돈다 (GPU 2개. 같은 장치면 "
                         "run_pair.py가 순서대로 돌려 한쪽만 끝난 쌍이 생길 수 있어 받지 않는다)")
    for d in devices:
        if not (d == "cpu" or re.fullmatch(r"cuda:\d+", d)):
            raise StartError(f"--devices는 cpu 또는 cuda:N이다: {d}")
        if not dry_run:
            try:
                T.resolve_device(d)
            except T.RunError as e:
                raise StartError(str(e)) from e


def _inside(p, root):
    try:
        Path(p).resolve().relative_to(Path(root).resolve())
        return True
    except ValueError:
        return False


def check_paths(runs_dir, group_dir, export_dir):
    if export_dir is None:
        return
    if _inside(export_dir, group_dir):
        raise StartError(f"--export-dir {export_dir}가 run group 폴더 {group_dir} 안에 있다. 밖에 둔다")
    if _inside(export_dir, REPO) and not _inside(export_dir, runs_dir):
        raise StartError(f"--export-dir {export_dir}가 저장소 안에 있다. 저장소에 파일이 생기면 커밋 확인(dirty)에 걸린다")


def check_required_records(required, records):
    """--require-record의 키가 이번 --record에 비지 않은 값으로 있는지. 없으면 StartError."""
    missing = [k for k in required if not records.get(k)]
    if missing:
        raise StartError(f"--require-record {missing}: 이번 실행의 --record에 비지 않은 값이 없다 (--record KEY=VALUE)")


# ---------- 지금 환경 ----------
def device_name(name):
    """장치 이름 (src.train.device_info와 같은 규칙. 기록의 세션 device.name과 대조한다). 지금 쓸 수 없는 장치는 None."""
    try:
        return T.device_info(T.resolve_device(name))["name"]
    except T.RunError:
        return None


def current_environment(cfg, cfg_bytes, runs_dir, devices=None):
    """패키지(src.train.package_info), 코드 커밋(src.train.resolve_commit과 같은 규칙), 설정 sha256, 캐시 data_sha256.
    devices를 주면 장치마다 이름(device_names. 쓸 수 없는 장치는 None)도 넣는다."""
    pk = T.package_info()
    code = T.resolve_commit(torch.device("cpu"), True, runs_dir)  # unknown이어도 예외 없이 받는다 (대조에서 어긋남)
    meta = _read_json(cache_dir(cfg) / "meta.json")
    out = {"packages": {k: pk.get(k) for k in PACKAGE_KEYS}, "platform": pk.get("platform"),
           "commit": code.get("commit"), "commit_source": code.get("source"), "dirty": code.get("dirty"),
           "status_lines": code.get("status_lines"),
           "config_sha256": sha256_bytes(cfg_bytes),
           "cache_dir": str(cache_dir(cfg)), "cache_data_sha256": (meta or {}).get("data_sha256")}
    if devices is not None:
        out["device_names"] = {d: device_name(d) for d in devices}
    return out


# ---------- 실행 폴더와 쌍의 판정 ----------
def run_dir_of(group_dir, fold, seed, model):
    return Path(group_dir) / T.run_name(fold, seed, model)


def _logged_epochs(d):
    """train_log.csv의 행 수 (진행 표시용)."""
    p = d / T.TRAIN_LOG
    if not p.is_file():
        return 0
    try:
        with open(p, encoding="utf-8", newline="") as fp:
            return sum(1 for _ in csv.DictReader(fp))
    except (OSError, ValueError, csv.Error):
        return None


def verify_state(d, epochs):
    """지금 best.pt(sha256)에 대한 verify 결과. state: pass, fail, missing."""
    best = d / T.CKPT_DIR / T.BEST
    out = {"state": "missing", "best_sha256": None, "file": None, "stale_results": 0}
    if not best.is_file():
        return out
    out["best_sha256"] = sha = sha256_file(best)
    hits = []
    vdir = d / VC.VERIFY_DIR
    for p in sorted(vdir.glob("*.json")) if vdir.is_dir() else []:
        obj = _read_json(p)
        if obj is None:
            continue
        if obj.get("best_sha256") == sha:
            hits.append((obj.get("checked_at") or "", p.name, obj))
        else:
            out["stale_results"] += 1
    fails = [h for h in hits if h[2].get("status") == "fail"]
    passes = [h for h in hits if h[2].get("status") == "pass" and h[2].get("last_epoch") == epochs]
    if fails:  # 같은 best.pt에 fail이 하나라도 있으면 다시 확인해 통과시키지 않는다
        out.update(state="fail", file=max(fails)[1])
    elif passes:
        out.update(state="pass", file=max(passes)[1])
    return out


def read_run(d, epochs, cfg_bytes):
    """실행 폴더 하나의 요약과 run_meta. 파일을 고치지 않는다."""
    d = Path(d)
    info = {"dir": str(d), "has_records": False, "failure": None, "last_pt": False, "best_pt": False,
            "end_status": None, "end_last_epoch": None, "logged_epochs": None, "n_sessions": 0, "meta_error": None,
            "training_problems": [], "verify": {"state": "missing"}}
    if not d.is_dir():
        info["training_problems"] = ["실행 폴더가 없다"]
        return info, None
    info["has_records"] = any(p.name != T.SMOKE_DIR for p in d.iterdir())
    if (d / T.FAILURE).exists():
        info["failure"] = _read_json(d / T.FAILURE) or {"where": "읽을 수 없는 failure.json"}
    info["last_pt"] = (d / T.CKPT_DIR / T.LAST).is_file()
    info["best_pt"] = (d / T.CKPT_DIR / T.BEST).is_file()
    info["logged_epochs"] = _logged_epochs(d)
    meta = _read_json(d / T.RUN_META) if (d / T.RUN_META).is_file() else None
    problems = []
    if meta is None:
        info["meta_error"] = "run_meta.json이 없거나 읽을 수 없다"
        problems.append(info["meta_error"])
    else:
        sessions = meta.get("sessions") or [{}]
        info["n_sessions"] = len(sessions)
        end = sessions[-1].get("end") or {}
        info["end_status"], info["end_last_epoch"] = end.get("status"), end.get("last_epoch")
        if info["end_status"] not in COMPLETE_END or info["end_last_epoch"] != epochs:
            problems.append(f"마지막 세션이 epoch {epochs}까지 끝나지 않았다 (상태 {info['end_status']}, "
                            f"마지막 epoch {info['end_last_epoch']})")
        if (meta.get("identity") or {}).get("config_sha256") != sha256_bytes(cfg_bytes):
            problems.append("식별 정보의 설정 sha256이 지금 설정 파일과 다르다")
    if not problems:
        try:
            T.check_records(d, epochs)
        except T.RunError as e:
            problems.append(str(e))
        copy = d / T.CONFIG_COPY
        if not copy.is_file() or copy.read_bytes() != cfg_bytes:
            problems.append(f"{T.CONFIG_COPY} 사본이 없거나 지금 설정 파일과 다르다")
        if not info["best_pt"]:
            problems.append("best.pt가 없다")
    info["training_problems"] = problems
    info["verify"] = verify_state(d, epochs)
    return info, meta


def _pair_results(group_dir, fold, seed):
    d = Path(group_dir) / RP.LOG_DIR / f"fold{fold}_seed{seed}"
    return sorted(d.glob(f"*/{RP.RESULT_FILE}")) if d.is_dir() else []


def failure_sources(group_dir, fold, seed, runs, models=MODELS):
    """(실패 기록 목록, 읽을 수 없는 기록 목록)."""
    group_dir = Path(group_dir)
    fails, unreadable = [], []
    for m in models:
        f = runs[m]["failure"]
        if f is not None:
            fails.append({"kind": "failure_json", "source": f"{T.run_name(fold, seed, m)}/{T.FAILURE}",
                          "detail": f"모델 {m}의 {T.FAILURE} (where {f.get('where')}, epoch {f.get('epoch')})"})
    fdir = group_dir / FAILURE_DIR
    for p in sorted(fdir.glob(f"fold{fold}_seed{seed}_*.json")) if fdir.is_dir() else []:
        obj = _read_json(p)
        fails.append({"kind": "final_cv_failure", "source": p.relative_to(group_dir).as_posix(),
                      "detail": (obj or {}).get("reason") or "실패 기록 (읽을 수 없다)"})
    for p in _pair_results(group_dir, fold, seed):
        obj = _read_json(p)
        rel = p.relative_to(group_dir).as_posix()
        if obj is None:
            unreadable.append(f"{rel}를 읽을 수 없다")
        elif obj.get("mode") in ("train", "resume") and obj.get("exit_code") in (RP.EXIT_PAIR_MISMATCH,
                                                                               RP.EXIT_PROCESS_FAILED):
            fails.append({"kind": "pair_result", "source": rel, "detail": _pair_result_text(obj, models)})
    for m in models:
        v = runs[m]["verify"]
        if v["state"] == "fail":
            fails.append({"kind": "verify", "source": f"{T.run_name(fold, seed, m)}/{VC.VERIFY_DIR}/{v['file']}",
                          "detail": f"모델 {m}: 지금 best.pt에 대한 verify_checkpoint 결과가 fail이다"})
    return fails, unreadable


def _pair_result_text(obj, models=MODELS):
    t = obj.get("timeout") or {}
    codes = {m: (obj.get("processes") or {}).get(m, {}).get("returncode") for m in models}
    text = f"run_pair.py 종료 코드 {obj.get('exit_code')} (모드 {obj.get('mode')}, 학습 프로세스 종료 코드 {codes}"
    if t.get("timed_out"):
        sec = t.get("seconds")
        text += f", 시간 상한 {sec:g}초 초과" if isinstance(sec, (int, float)) else f", 시간 상한 {sec}초 초과"
    mism = (obj.get("pair_check") or {}).get("mismatches")
    if mism:
        text += f", 대조 불일치 {len(mism)}개"
    return text + ")"


def judge_pair(group_dir, fold, seed, epochs, cfg_bytes, models=MODELS):
    """쌍 하나의 판정 (모듈 설명의 상태). 파일을 고치지 않는다. models가 A 하나면 짝 대조(check_pair)를 하지 않는다."""
    dirs = {m: run_dir_of(group_dir, fold, seed, m) for m in models}
    read = {m: read_run(dirs[m], epochs, cfg_bytes) for m in models}
    runs = {m: read[m][0] for m in models}
    out = {"fold_id": fold, "seed": seed, "state": None, "reasons": [], "failures": [], "verify_needed": [],
           "runs": runs}
    fails, unreadable = failure_sources(group_dir, fold, seed, runs, models)
    if fails:
        out.update(state=FAILED, failures=fails, reasons=[f["detail"] for f in fails])
        return out
    if unreadable:
        out.update(state=BLOCKED, reasons=unreadable)
        return out
    if not any(r["has_records"] for r in runs.values()):
        out["state"] = NOT_STARTED
        return out
    if all(not r["training_problems"] for r in runs.values()):
        mism = []
        try:
            if len(models) == 2:
                mism = T.check_pair(dirs["A"], dirs["B"])
        except Exception as e:  # noqa: BLE001  기록을 읽지 못했다
            mism = [f"check_pair를 돌리지 못했다 ({type(e).__name__}: {e})"]
        if mism:
            f = {"kind": "check_pair", "source": "src.train.check_pair",
                 "detail": f"두 실행이 끝까지 갔는데 대조에서 어긋난 항목이 {len(mism)}개다: {mism[:5]}"}
            out.update(state=FAILED, failures=[f], reasons=[f["detail"]])
            return out
        need = [m for m in models if runs[m]["verify"]["state"] != "pass"]
        if not need:
            out["state"] = COMPLETE
        elif all(runs[m]["last_pt"] for m in need):
            out.update(state=NEEDS_VERIFY, verify_needed=need,
                       reasons=[f"모델 {m}: 지금 best.pt에 대한 verify pass 기록이 없다" for m in need])
        else:
            out.update(state=BLOCKED, reasons=[f"모델 {m}: verify pass 기록이 없고 last.pt가 없어 확인할 수 없다"
                                               for m in need if not runs[m]["last_pt"]])
        return out
    blocked = []
    for m in models:
        try:
            T.check_out_dir(dirs[m], True, False)
        except T.RunError as e:
            blocked.append(f"모델 {m}: {e}")
    if not blocked:
        out.update(state=INTERRUPTED, reasons=[
            f"모델 {m}: train_log epoch {runs[m]['logged_epochs']}, 마지막 세션 {runs[m]['end_status']}" for m in models])
    else:
        out.update(state=BLOCKED, reasons=blocked + [
            "이 쌍은 이어 갈 수 없다. 이 스크립트는 폴더를 지우거나 옮기지 않는다. 사람이 원인을 확인한 뒤 정한다"])
    return out


# ---------- 환경 대조 ----------
def group_run_metas(group_dir):
    """{폴더 이름: run_meta}. 읽을 수 없는 run_meta는 None."""
    out = {}
    g = Path(group_dir)
    for d in sorted(g.iterdir()) if g.is_dir() else []:
        if d.is_dir() and RUN_DIR_RE.fullmatch(d.name) and (d / T.RUN_META).is_file():
            out[d.name] = _read_json(d / T.RUN_META)
    return out


def _distinct(pairs):
    """[(값, 위치)] -> {값의 JSON: [위치]} (값 순서는 처음 나온 순서)."""
    out = {}
    for v, where in pairs:
        out.setdefault(json.dumps(v, sort_keys=True, ensure_ascii=False), []).append(where)
    return out


def _many(name, groups, problems, limit=4):
    if len(groups) > 1:
        parts = [f"{k} ({', '.join(w[:limit])}{' 외' if len(w) > limit else ''})" for k, w in groups.items()]
        problems.append(f"{name}가 하나가 아니다: " + " / ".join(parts))


def environment_check(metas, current, plan, required_records=(), models=MODELS):
    """metas: {폴더 이름: run_meta 또는 None}, current: current_environment 결과(main이 이번 --record를 records로 더한다.
    평가 관문은 None). required_records: 모든 세션(과 current의 records)에 비지 않은 값으로 있어야 하는 external 키.
    {"ok", "problems", "values"}."""
    problems, pk, commits, ident = [], [], [], {k: [] for k in SHARED_IDENTITY_KEYS}
    per_fold = {}
    devs, rec_keys = [], tuple(dict.fromkeys(tuple(COMPARED_RECORDS) + tuple(required_records)))
    recs = {k: [] for k in rec_keys}
    planned = {T.run_name(f, s, m) for f, s in plan for m in models}
    keys = T.compared_package_keys([(sess or {}).get("packages") for meta in metas.values() if meta is not None
                                    for sess in meta.get("sessions") or []])
    for name, meta in sorted(metas.items()):
        if name not in planned:
            problems.append(f"계획(설정의 fold와 seed) 밖의 실행 폴더가 있다: {name}")
        if meta is None:
            problems.append(f"{name}/run_meta.json을 읽을 수 없다")
            continue
        f, s, m = RUN_DIR_RE.fullmatch(name).groups()
        if (meta.get("fold_id"), meta.get("seed"), meta.get("model_type")) != (int(f), int(s), m):
            problems.append(f"{name}: run_meta.json의 fold, seed, model_type이 폴더 이름과 다르다")
        for i, sess in enumerate(meta.get("sessions") or [], 1):
            where = f"{name} 세션 {i}"
            pk.append(({k: (sess.get("packages") or {}).get(k) for k in keys}, where))
            code = sess.get("code") or {}
            commits.append((code.get("commit"), where))
            if code.get("commit") in (None, "unknown"):
                problems.append(f"{where}: 코드 커밋을 알 수 없다")
            if code.get("dirty"):
                problems.append(f"{where}: 커밋되지 않은 변경(dirty)이 있는 코드로 돌았다")
            devs.append(((sess.get("device") or {}).get("name"), where))
            ext = sess.get("external") or {}
            for k in rec_keys:
                recs[k].append((ext.get(k), where))
                if k in required_records and not ext.get(k):
                    problems.append(f"{where}: external 기록 {k}가 없거나 비었다 (--require-record {k})")
        idn = meta.get("identity") or {}
        for k in SHARED_IDENTITY_KEYS:
            ident[k].append((idn.get(k), name))
        for k in FOLD_IDENTITY_KEYS:
            per_fold.setdefault((int(f), k), []).append((idn.get(k), name))
    if current is not None:
        pk.append(({k: current["packages"].get(k) for k in keys}, "지금 환경"))
        commits.append((current["commit"], "지금 코드"))
        ident["config_sha256"].append((current["config_sha256"], "지금 설정 파일"))
        if current["cache_data_sha256"] is not None:
            ident["cache_data_sha256"].append((current["cache_data_sha256"], "지금 캐시 meta.json"))
        else:
            problems.append(f"지금 캐시의 meta.json을 읽을 수 없다 ({current.get('cache_dir')}. 환경변수 LOGMEL_CACHE_DIR)")
        if current["commit"] in (None, "unknown"):
            problems.append("지금 코드 커밋을 알 수 없다 (git 저장소에서 실행한다)")
        if current["dirty"]:
            problems.append(f"지금 저장소에 커밋되지 않은 변경이 있다 ({(current.get('status_lines') or [])[:5]})")
        for d, n in (current.get("device_names") or {}).items():
            if n is not None:  # 알 수 없는 장치(dry-run에서 CUDA 없음)는 뺀다. 실제 실행은 check_devices가 먼저 확인한다
                devs.append((n, f"지금 장치 {d}"))
        if current.get("records") is not None:
            for k in rec_keys:
                v = current["records"].get(k)
                recs[k].append((v, "이번 실행의 --record"))
                if k in required_records and not v:
                    problems.append(f"이번 실행의 --record에 {k}가 없거나 비었다 (--require-record {k})")
    groups = {"packages": _distinct(pk), "code_commit": _distinct(commits), "device_name": _distinct(devs)}
    groups.update({f"external.{k}": _distinct(v) for k, v in recs.items()})
    groups.update({k: _distinct(v) for k, v in ident.items() if v})
    for name, g in groups.items():
        _many(name, g, problems)
    for (f, k), v in sorted(per_fold.items()):
        _many(f"fold {f}의 {k}", _distinct(v), problems)
    values = {name: [json.loads(k) for k in g] for name, g in groups.items()}
    return {"ok": not problems, "problems": problems, "values": values}


def show_environment(check, current):
    pk = current["packages"]
    say(f"지금 환경: python {pk['python']}, torch {pk['torch']}, torchvision {pk['torchvision']}, numpy {pk['numpy']}, "
        f"cuda {pk['cuda']}, cudnn {pk['cudnn']}, transformers {pk.get('transformers')}, "
        f"safetensors {pk.get('safetensors')}")
    say(f"지금 코드 커밋 {current['commit']} ({current['commit_source']}, dirty {current['dirty']}), 설정 sha256 "
        f"{current['config_sha256']}, 캐시 data_sha256 {current['cache_data_sha256']}")
    if current.get("device_names") is not None:
        say("지금 장치 이름: " + ", ".join(f"{d} {n}" for d, n in current["device_names"].items()))
    recs = current.get("records") or {}
    say("이번 실행의 대조 기록: " + ", ".join(f"{k} {recs.get(k)}" for k in COMPARED_RECORDS))
    if check["ok"]:
        say("환경 대조: 모든 실행 기록과 지금 환경의 패키지, 커밋, 장치 이름, 컨테이너 이미지, 설정, 데이터 식별 정보가 같다")
    else:
        banner("경고: 환경이나 실행 기록이 서로 다르다. 아무것도 돌리지 않는다", check["problems"])


# ---------- 가져오기 ----------
@dataclass
class ImportItem:
    rel: str  # <run group>/...
    sha256: str
    size: int
    origin: str
    path: Path  # zip 파일이거나 원본 파일
    member: str = None  # zip 안의 이름 (zip이 아니면 None)
    hashed: bool = False  # sha256을 출처 파일에서 직접 계산했다 (manifest의 값이 아니다)


def _item_chunks(it):
    if it.member is None:
        with open(it.path, "rb") as fp:
            while True:
                b = fp.read(1 << 22)
                if not b:
                    return
                yield b
    else:
        with zipfile.ZipFile(it.path) as zf, zf.open(it.member) as fp:
            while True:
                b = fp.read(1 << 22)
                if not b:
                    return
                yield b


def _item_digest(it):
    h, n = hashlib.sha256(), 0
    for b in _item_chunks(it):
        h.update(b)
        n += len(b)
    return h.hexdigest(), n


def _safe_rel(name, group):
    if not name or "\\" in name or name.startswith("/"):
        return None
    parts = name.split("/")
    if len(parts) < 2 or parts[0] != group or any(p in ("", ".", "..") for p in parts):
        return None
    return name


def _import_excluded(rel):
    parts = rel.split("/")
    if len(parts) == 2 and parts[1] == STATUS_FILE:
        return "상태 파일 (기록에서 다시 만든다)"
    if parts[1] == IMPORT_LEDGER_DIR:
        return "가져오기 기록 (세션마다 따로 둔다)"
    if TEMP_NAME_RE.search(parts[-1]):
        return "쓰다 만 임시 파일"
    return None


def _zip_manifest(zf, path):
    try:
        man = json.loads(zf.read(EXPORT_MANIFEST).decode("utf-8"))
    except (KeyError, ValueError) as e:
        raise StartError(f"{path}: {EXPORT_MANIFEST}가 없거나 읽을 수 없다 ({type(e).__name__})") from e
    if man.get("format") != EXPORT_FORMAT:
        raise StartError(f"{path}: 내보내기 형식이 {EXPORT_FORMAT}가 아니다")
    return man


def _items_from_manifest(man, origin, group, path_of, member_of):
    if man.get("run_group") != group:
        raise StartError(f"{origin}: run group {man.get('run_group')!r}의 내보내기다 (지금 {group!r})")
    out = []
    for f in man.get("files") or []:
        rel = _safe_rel(f.get("path"), group)
        if rel is None or not isinstance(f.get("sha256"), str) or not isinstance(f.get("size"), int):
            raise StartError(f"{origin}: manifest의 항목이 규칙에 맞지 않는다: {f!r}")
        out.append(ImportItem(rel, f["sha256"], f["size"], f"{origin}:{rel}", path_of(rel), member_of(rel)))
    return out


def collect_import_items(sources, group):
    """(항목 목록, 출처 요약, 빼고 넘어간 zip 목록). 출처를 읽기만 한다."""
    items, summary, ignored = [], [], []
    for src in sources:
        src = Path(src)
        found = []
        if src.is_file() and src.suffix == ".zip":
            zips = [src]
        elif src.is_dir():
            zips = sorted(p for p in src.rglob("*.zip") if p.is_file())
        else:
            raise StartError(f"--import-from {src}가 없거나 zip 파일이나 폴더가 아니다")
        for z in zips:
            try:
                with zipfile.ZipFile(z) as zf:
                    names = set(zf.namelist())
                    if EXPORT_MANIFEST not in names:
                        ignored.append(f"{z} (맨 위에 {EXPORT_MANIFEST}가 없다)")
                        continue
                    man = _zip_manifest(zf, z)
                    files = _items_from_manifest(man, str(z), group, lambda rel, z=z: z, lambda rel: rel)
                    extra = names - {f.rel for f in files} - {EXPORT_MANIFEST}
                    missing = {f.rel for f in files} - names
                    if missing or [n for n in extra if not n.endswith("/")]:
                        raise StartError(f"{z}: zip의 파일과 manifest가 맞지 않는다 (manifest에만 {sorted(missing)[:5]}, "
                                         f"zip에만 {sorted(extra)[:5]})")
            except zipfile.BadZipFile as e:
                raise StartError(f"{z}: zip을 열 수 없다 ({e})") from e
            found += files
        if src.is_dir():
            for mp in sorted(src.rglob(EXPORT_MANIFEST)):  # 내보내기 zip을 푼 폴더
                man = _read_json(mp)
                if man is None or man.get("format") != EXPORT_FORMAT:
                    raise StartError(f"{mp}를 읽을 수 없거나 형식이 다르다")
                root = mp.parent
                found += _items_from_manifest(man, str(mp), group, lambda rel, root=root: root / rel, lambda rel: None)
            # 실행 기록 폴더 (<어딘가>/<run group>/...). 이전 RUNS_DIR의 runs 폴더를 준 경우. 내보내기 zip을
            # 푼 폴더 안의 <run group>/은 위에서 manifest로 읽었으므로 뺀다
            trees = ([src] if src.name == group else []) + sorted(p for p in src.rglob(group) if p.is_dir())
            for tree in trees:
                if (tree.parent / EXPORT_MANIFEST).is_file():
                    continue
                for p in sorted(tree.rglob("*")):
                    if p.is_file():
                        rel = p.relative_to(tree.parent).as_posix()
                        found.append(ImportItem(rel, sha256_file(p), p.stat().st_size, f"{src}:{rel}", p,
                                                hashed=True))
        if not found:
            raise StartError(f"--import-from {src}에서 가져올 기록을 찾지 못했다 (내보내기 zip, 그것을 푼 폴더, "
                             f"{group}/ 폴더)")
        summary.append({"source": str(src), "files": len(found), "zips": [str(z) for z in zips]})
        items += found
    return items, summary, ignored


def _ledger(group_dir):
    """이 세션의 가져오기 기록에서 {(경로, sha256)}."""
    out = set()
    d = Path(group_dir) / IMPORT_LEDGER_DIR
    for p in sorted(d.glob("*.json")) if d.is_dir() else []:
        obj = _read_json(p) or {}
        out.update((f.get("path"), f.get("sha256")) for f in obj.get("files") or [])
    return out


def _read_item(it):
    return b"".join(_item_chunks(it))


def plan_import(sources, group, runs_dir):
    """가져오기 계획. 출처를 읽기만 하고 아무것도 복사하지 않는다. 충돌이 있으면 StartError."""
    runs_dir, group_dir = Path(runs_dir), Path(runs_dir) / group
    raw, summary, ignored = collect_import_items(sources, group)
    by_rel, conflicts, excluded = {}, [], []
    for it in raw:
        why = _import_excluded(it.rel)
        if why:
            excluded.append({"path": it.rel, "reason": why})
            continue
        prev = by_rel.get(it.rel)
        if prev is None:
            by_rel[it.rel] = it
        elif prev.sha256 != it.sha256:
            conflicts.append(f"{it.rel}: 출처마다 내용이 다르다 ({prev.origin}, {it.origin}). 가장 최근 세션의 기록만 붙인다")
    ledger = _ledger(group_dir)
    copy, same, superseded = [], [], []
    for rel, it in sorted(by_rel.items()):
        dest = runs_dir / rel
        if dest.is_dir() or (dest.exists() and not dest.is_file()):
            conflicts.append(f"{rel}: RUNS_DIR에 같은 이름의 폴더가 있다")
        elif dest.is_file():
            if dest.stat().st_size == it.size and sha256_file(dest) == it.sha256:
                same.append(rel)
            elif (rel, it.sha256) in ledger:
                superseded.append(rel)  # 이 세션에서 전에 가져온 파일이 그 뒤 resume으로 바뀌었다
            else:
                conflicts.append(f"{rel}: RUNS_DIR에 내용이 다른 파일이 이미 있다. 덮어쓰지 않는다")
        else:
            copy.append(it)
    for it in copy:  # 복사하기 전에 출처 파일이 manifest의 sha256과 크기와 같은지 모두 본다 (하나라도 다르면 복사하지 않는다)
        if not it.hashed:
            try:
                got = _item_digest(it)
            except (OSError, zipfile.BadZipFile, KeyError) as e:
                conflicts.append(f"{it.origin}: 읽을 수 없다 ({type(e).__name__})")
                continue
            if got != (it.sha256, it.size):
                conflicts.append(f"{it.origin}: 내용의 sha256이나 크기가 manifest와 다르다")
    if conflicts:
        raise StartError("가져오기 충돌로 아무것도 복사하지 않았다: " + "; ".join(conflicts[:10])
                         + (f" ... 외 {len(conflicts) - 10}개" if len(conflicts) > 10 else ""))
    metas = {}
    for it in copy:
        parts = it.rel.split("/")
        if len(parts) == 3 and parts[2] == T.RUN_META and RUN_DIR_RE.fullmatch(parts[1]):
            try:
                metas[parts[1]] = json.loads(_read_item(it).decode("utf-8"))
            except ValueError:
                metas[parts[1]] = None
    return {"copy": copy, "same": same, "superseded": superseded, "excluded": excluded, "ignored_zips": ignored,
            "sources": summary, "candidate_metas": metas,
            "bytes": sum(it.size for it in copy)}


def import_failure_hints(plan):
    """복사할 파일 가운데 실패 기록. dry-run은 가져오기 전 RUNS_DIR만 판정하므로 이것을 따로 본다 (verify fail은 보지
    않는다. 가져온 뒤의 판정이 본다)."""
    out = []
    for it in plan["copy"]:
        parts = it.rel.split("/")
        if len(parts) == 3 and RUN_DIR_RE.fullmatch(parts[1]) and parts[2] == T.FAILURE:
            out.append(f"{it.rel} (실행의 {T.FAILURE})")
        elif len(parts) == 3 and parts[1] == FAILURE_DIR:
            out.append(f"{it.rel} (실패 기록)")
        elif len(parts) == 5 and parts[1] == RP.LOG_DIR and parts[4] == RP.RESULT_FILE:
            try:
                obj = json.loads(_read_item(it).decode("utf-8"))
            except ValueError:
                obj = {}
            if obj.get("mode") in ("train", "resume") and obj.get("exit_code") in (RP.EXIT_PAIR_MISMATCH,
                                                                                   RP.EXIT_PROCESS_FAILED):
                out.append(f"{it.rel} ({_pair_result_text(obj)})")
    return out


def _copy_stream(read_chunks, dest, want_sha, want_size):
    # 임시 이름은 복사마다 다르다 (끊긴 복사가 남긴 임시 파일과 겹쳐 다시 가져오기가 막히지 않게)
    tmp = dest.with_name(f".{dest.name}.{os.getpid()}.{time.monotonic_ns()}.importing")
    h, n = hashlib.sha256(), 0
    with open(tmp, "xb") as out:
        for chunk in read_chunks():
            h.update(chunk)
            n += len(chunk)
            out.write(chunk)
        out.flush()
        os.fsync(out.fileno())
    if h.hexdigest() != want_sha or n != want_size:
        raise StartError(f"{dest}: 복사한 내용의 sha256이나 크기가 출처의 기록과 다르다. 임시 파일 {tmp}를 남겼다")
    if dest.exists():
        raise StartError(f"{dest}가 복사 도중 생겼다. 덮어쓰지 않는다. 임시 파일 {tmp}를 남겼다")
    os.rename(tmp, dest)


def apply_import(plan, runs_dir, group_dir):
    """계획의 파일을 복사한다. 끝에 가져오기 기록을 남긴다."""
    runs_dir = Path(runs_dir)
    done = []
    try:
        for it in plan["copy"]:
            dest = runs_dir / it.rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            try:
                _copy_stream(lambda it=it: _item_chunks(it), dest, it.sha256, it.size)
            except (OSError, zipfile.BadZipFile, KeyError) as e:
                raise StartError(f"{dest}를 복사하지 못했다 ({type(e).__name__}: {e}). 그때까지 복사한 {len(done)}개는 "
                                 "남겨 두었다 (가져오기 기록에 있다)") from e
            done.append({"path": it.rel, "sha256": it.sha256, "size": it.size, "origin": it.origin})
    finally:
        if done or plan["superseded"]:
            write_new_json(Path(group_dir) / IMPORT_LEDGER_DIR, f"import_{_stamp()}", {
                "format": "tone_emotion_final_cv_import_v1", "imported_at": _now(), "sources": plan["sources"],
                "files": done, "skipped_same": len(plan["same"]), "skipped_superseded": plan["superseded"],
                "complete": len(done) == len(plan["copy"])})
    return {"copied": len(done), "bytes": sum(x["size"] for x in done), "skipped_same": len(plan["same"]),
            "skipped_superseded": len(plan["superseded"]), "excluded": len(plan["excluded"])}


# ---------- 내보내기 ----------
def export_name(group, fold, seed, state):
    return f"final_cv_{group}_fold{fold}_seed{seed}_{state}.zip"


def pair_export_files(group_dir, fold, seed, state, models=MODELS):
    """(넣을 파일, 뺀 파일과 이유)."""
    group_dir = Path(group_dir)
    files, excluded = [], []
    roots = [run_dir_of(group_dir, fold, seed, m) for m in models]
    roots.append(group_dir / RP.LOG_DIR / f"fold{fold}_seed{seed}")
    cands = [p for r in roots if r.is_dir() for p in sorted(r.rglob("*")) if p.is_file()]
    fdir = group_dir / FAILURE_DIR
    cands += sorted(fdir.glob(f"fold{fold}_seed{seed}_*.json")) if fdir.is_dir() else []
    for p in cands:
        rel = p.relative_to(group_dir.parent).as_posix()
        if TEMP_NAME_RE.search(p.name):
            excluded.append({"path": rel, "reason": "쓰다 만 임시 파일"})
        elif state == COMPLETE and p.name == T.LAST and p.parent.name == T.CKPT_DIR:
            excluded.append({"path": rel, "reason": "complete 쌍의 last.pt (resume하지 않고 평가는 best.pt를 쓴다)"})
        else:
            files.append(p)
    return files, excluded


def write_export_zip(zip_path, files, base, manifest):
    """files를 base 기준 경로로 묶는다. 다 쓴 뒤 이름을 바꾼다. 있는 파일은 덮어쓰지 않는다."""
    if zip_path.exists():
        raise StartError(f"{zip_path}가 이미 있다")
    partial = zip_path.with_name(f".{zip_path.name}.{_stamp()}.{os.getpid()}.partial")
    entries = []
    with zipfile.ZipFile(partial, "x", allowZip64=True) as zf:
        for p in files:
            rel = p.relative_to(base).as_posix()
            zi = zipfile.ZipInfo.from_file(p, rel)
            # 체크포인트(.pt)는 압축해도 거의 줄지 않아 그대로 넣는다
            zi.compress_type = zipfile.ZIP_STORED if p.suffix == ".pt" else zipfile.ZIP_DEFLATED
            h, n = hashlib.sha256(), 0
            with open(p, "rb") as src, zf.open(zi, "w", force_zip64=p.stat().st_size > 2 ** 30) as dst:
                while True:
                    b = src.read(1 << 22)
                    if not b:
                        break
                    h.update(b)
                    n += len(b)
                    dst.write(b)
            entries.append({"path": rel, "size": n, "sha256": h.hexdigest()})
        zf.writestr(EXPORT_MANIFEST, json_bytes({**manifest, "files": entries}))
    if zip_path.exists():
        raise StartError(f"{zip_path}가 쓰는 도중 생겼다. 덮어쓰지 않는다 ({partial}를 남겼다)")
    os.rename(partial, zip_path)
    return entries


def existing_export_ok(zip_path, group, fold, seed, state):
    try:
        with zipfile.ZipFile(zip_path) as zf:
            man = _zip_manifest(zf, zip_path)
    except (zipfile.BadZipFile, OSError) as e:
        raise StartError(f"{zip_path}를 열 수 없다 ({e}). 덮어쓰지 않는다") from e
    if (man.get("run_group"), man.get("fold_id"), man.get("seed"), man.get("state")) != (group, fold, seed, state):
        raise StartError(f"{zip_path}의 manifest가 이름과 다르다")
    return True


def export_pending(group_dir, group, export_dir, judgments, environment=None, models=MODELS, min_free=MIN_FREE_BYTES):
    """complete나 failed인데 export_dir에 아직 zip이 없는 쌍을 내보낸다. [만든 zip 요약]. environment는 manifest에 함께
    적는 지금 환경과 환경 대조 결과다. min_free는 쌍 시작 전 여유 공간 하한(min_free_bytes)이고 zip을 쓸 때 그 4분의 1을
    남긴다."""
    if export_dir is None:
        return []
    export_dir = Path(export_dir)
    export_dir.mkdir(parents=True, exist_ok=True)
    made = []
    for (fold, seed), j in judgments.items():
        if j["state"] not in (COMPLETE, FAILED):
            continue
        zp = export_dir / export_name(group, fold, seed, j["state"])
        if zp.exists() and existing_export_ok(zp, group, fold, seed, j["state"]):
            continue
        free = shutil.disk_usage(export_dir).free
        files, excluded = pair_export_files(group_dir, fold, seed, j["state"], models)
        need = sum(p.stat().st_size for p in files)
        if need + min_free // 4 > free:
            raise StartError(f"{export_dir}의 여유 공간 {free:,} bytes가 내보낼 {need:,} bytes에 비해 부족하다")
        manifest = {"format": EXPORT_FORMAT, "created_at": _now(), "run_group": group, "fold_id": fold, "seed": seed,
                    "state": j["state"], "excluded": excluded, "judgment": _slim(j), "environment": environment,
                    "note": "scripts/run_final_cv.py가 만들었다. --import-from으로 RUNS_DIR에 복사해 이어 간다"}
        try:
            entries = write_export_zip(zp, files, Path(group_dir).parent, manifest)
        except OSError as e:
            raise StartError(f"{zp}를 만들지 못했다 ({type(e).__name__}: {e})") from e
        size = zp.stat().st_size
        say(f"내보냈다: {zp} (파일 {len(entries)}개, 뺀 파일 {len(excluded)}개, {size / 2 ** 20:.1f} MB)")
        made.append({"path": str(zp), "fold_id": fold, "seed": seed, "state": j["state"], "files": len(entries),
                     "excluded": len(excluded), "bytes": size})
    return made


def _slim(j):
    """상태 파일과 manifest에 넣는 판정 (실행 폴더의 큰 항목은 뺀다)."""
    keep = ("has_records", "failure", "last_pt", "best_pt", "end_status", "end_last_epoch", "logged_epochs",
            "n_sessions", "meta_error", "training_problems", "verify")
    return {**{k: j[k] for k in ("fold_id", "seed", "state", "reasons", "failures", "verify_needed")},
            "runs": {m: {k: r.get(k) for k in keep} for m, r in j["runs"].items()}}


# ---------- 하위 프로세스 ----------
def script_command(kind, argv):
    script = {"run_pair": "run_pair.py", "verify": "verify_checkpoint.py"}[kind]
    return [sys.executable, str(REPO / "scripts" / script), *argv]


def run_subprocess(cmd):
    """저장소 루트에서 cmd를 돌리고 출력을 그대로 보여 준다. 종료 코드를 돌려준다.

    하위 프로세스는 새 세션에서 띄운다 (터미널의 Ctrl-C가 프로세스 그룹 전체에 가도 run_pair.py는 여기서
    넘기는 SIGINT 한 번만 받는다). Ctrl-C를 받으면 하위 프로세스에 SIGINT를 넘기고, 정리하는 동안(최대
    INTERRUPT_WAIT_SECONDS) 다음 Ctrl-C를 무시하며 출력을 계속 읽은 뒤 KeyboardInterrupt를 다시 던진다.
    """
    env = dict(os.environ, PYTHONUNBUFFERED="1")
    proc = subprocess.Popen(cmd, cwd=str(REPO), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            start_new_session=True)

    def pump():
        for raw in iter(proc.stdout.readline, b""):
            sys.stdout.write(raw.decode("utf-8", "replace"))
            sys.stdout.flush()

    reader = threading.Thread(target=pump, daemon=True)
    reader.start()
    try:
        code = proc.wait()
    except KeyboardInterrupt:
        try:
            previous = signal.signal(signal.SIGINT, signal.SIG_IGN)
        except ValueError:  # 주 스레드가 아니다
            previous = None
        try:
            proc.send_signal(signal.SIGINT)
            try:
                proc.wait(timeout=INTERRUPT_WAIT_SECONDS)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            reader.join(timeout=10)
        finally:
            if previous is not None:
                signal.signal(signal.SIGINT, previous)
        raise
    reader.join()
    proc.stdout.close()
    return code


def default_run_command(kind, argv):
    cmd = script_command(kind, argv)
    say("$ " + shlex.join(cmd))
    return run_subprocess(cmd)


def pair_argv(args, runs_dir, fold, seed, resume, timeout):
    """run_pair.py 인자. A와 B의 차이는 run_pair.py가 --model과 --device로만 만든다."""
    out = ["--fold", str(fold), "--seed", str(seed), "--run-group", args.run_group, "--devices", *args.devices,
           "--runs-dir", str(runs_dir), "--config", str(Path(args.config).resolve()),
           "--timeout-seconds", repr(timeout)]
    if getattr(args, "models", "AB") != "AB":
        out += ["--models", args.models]
    if resume:
        out.append("--resume")
    for r in args.record:
        out += ["--record", r]
    return out


def verify_argv(args, run_dir, device):
    return [str(run_dir), "--device", device, "--config", str(Path(args.config).resolve())]


# ---------- 상태 파일 ----------
def write_failure(group_dir, group, fold, seed, kind, reason, details):
    obj = {"format": "tone_emotion_final_cv_failure_v1", "recorded_at": _now(), "run_group": group, "fold_id": fold,
           "seed": seed, "kind": kind, "reason": reason, "details": details,
           "note": "scripts/run_final_cv.py가 썼다. 이 기록이 있으면 이 쌍과 남은 쌍을 돌리지 않는다. 지우거나 "
                   "고치지 않는다"}
    p = write_new_json(Path(group_dir) / FAILURE_DIR, f"fold{fold}_seed{seed}_{_stamp()}", obj)
    say(f"실패 기록 {p}")
    return p


def counts(judgments):
    out = {s: 0 for s in STATES}
    for j in judgments.values():
        out[j["state"]] += 1
    return out


def timing(group_dir, plan, judgments, models=MODELS):
    """끝난 쌍의 run_pair 시간(pair_result.json의 프로세스 시간 가운데 긴 쪽)으로 남은 시간을 어림한다."""
    secs = []
    for (f, s) in plan:
        if judgments[(f, s)]["state"] != COMPLETE:
            continue
        for p in _pair_results(group_dir, f, s):
            obj = _read_json(p) or {}
            if obj.get("exit_code") == 0 and obj.get("mode") in ("train", "resume"):
                t = [(obj.get("processes") or {}).get(m, {}).get("seconds") for m in models]
                if all(isinstance(x, (int, float)) for x in t):
                    secs.append(max(t))
    left = sum(1 for j in judgments.values() if j["state"] in (NOT_STARTED, INTERRUPTED))
    mean = sum(secs) / len(secs) if secs else None
    return {"run_pair_seconds_of_finished": secs, "mean_seconds": mean, "pairs_left": left,
            "estimate_seconds_left": mean * left if mean is not None else None}


def show_plan(plan, judgments, timeout):
    say(f"순서 (seed마다 fold 0~{max(f for f, _ in plan)}), 한 쌍의 시간 상한 {timeout:g}초 (stage4.pair_timeout_seconds)")
    action = {COMPLETE: "건너뛴다", NOT_STARTED: "run_pair.py로 처음부터", INTERRUPTED: "run_pair.py --resume",
              NEEDS_VERIFY: "verify_checkpoint.py만", FAILED: "멈춘다 (실패 기록)", BLOCKED: "멈춘다 (사람이 확인)"}
    for i, (f, s) in enumerate(plan, 1):
        j = judgments[(f, s)]
        say(f"  {i:>2}. fold {f} seed {s}: {j['state']:<12} {action[j['state']]}")
        if j["state"] != COMPLETE:
            for r in j["reasons"][:4]:
                say(f"        {r}")
    c = counts(judgments)
    say("합계: " + ", ".join(f"{k} {v}" for k, v in c.items() if v))


class Status:
    def __init__(self, args, argv, cfg_path, cfg_bytes, cfg, timeout, runs_dir, group_dir, plan, current,
                 models=MODELS, shard=(1, 1)):
        self.path = Path(group_dir) / (STATUS_FILE if shard == (1, 1) else SHARD_STATUS_FILE.format(*shard))
        self.dry_run = args.dry_run
        self.models = models
        self.obj = {
            "format": "tone_emotion_final_cv_status_v1",
            "note": "scripts/run_final_cv.py가 실행마다 기록에서 다시 만든다. val과 test 지표 값은 넣지 않는다",
            "run_group": args.run_group, "runs_dir": str(runs_dir),
            "config": {"path": str(cfg_path), "sha256": sha256_bytes(cfg_bytes), "epochs": cfg["training"]["epochs"],
                       "seeds": list(cfg["training"]["seeds"]), "n_folds": cfg["data"]["n_folds"],
                       "pair_timeout_seconds": timeout},
            "plan": [{"order": i, "fold_id": f, "seed": s} for i, (f, s) in enumerate(plan, 1)],
            "environment": {"current": current, "check": None},
            "pairs": [], "counts": None, "all_complete": False, "timing": None,
            "invocation": {"started_at": _now(), "argv": list(argv), "dry_run": args.dry_run,
                           "devices": list(args.devices), "required_records": list(args.require_record),
                           "export_dir": str(args.export_dir) if args.export_dir else None,
                           "import": None, "actions": [], "exports": [], "ended_at": None, "exit_code": None,
                           "stop": None},
        }
        if models != MODELS:  # 기본(A와 B, 조각 없음)의 상태 파일 형식은 그대로 둔다
            self.obj["invocation"]["models"] = list(models)
        if shard != (1, 1):
            self.obj["invocation"]["shard"] = {"k": shard[0], "n": shard[1]}

    def environment(self):
        return {"current": self.obj["environment"]["current"], "check": self.obj["environment"]["check"]}

    def update(self, judgments, plan, group_dir, env_check=None):
        if env_check is not None:
            self.obj["environment"]["check"] = env_check
        self.obj["pairs"] = [_slim(judgments[p]) for p in plan]
        self.obj["counts"] = counts(judgments)
        self.obj["all_complete"] = all(judgments[p]["state"] == COMPLETE for p in plan)
        self.obj["timing"] = timing(group_dir, plan, judgments, self.models)
        self.write()

    def write(self):
        self.obj["updated_at"] = _now()
        if self.dry_run:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        T.write_json(self.path, self.obj)

    def finish(self, code, reason, pair=None, detail=None):
        inv = self.obj["invocation"]
        inv.update(ended_at=_now(), exit_code=code)
        if code != EXIT_OK:
            inv["stop"] = {"reason": reason, "pair": None if pair is None else {"fold_id": pair[0], "seed": pair[1]},
                           "detail": detail}
        self.write()
        if code == EXIT_OK:
            say(reason)
        else:
            where = "" if pair is None else f" (fold {pair[0]} seed {pair[1]})"
            banner(f"멈춤{where}: {reason}. 종료 코드 {code}", [detail] if detail else [])
        if not self.dry_run:
            say(f"상태 파일 {self.path}")
        return code


# ---------- 실행 ----------
def judge_all(group_dir, plan, epochs, cfg_bytes, models=MODELS):
    return {p: judge_pair(group_dir, p[0], p[1], epochs, cfg_bytes, models) for p in plan}


def foreign_failures(group_dir, units, models=MODELS):
    """다른 조각(--shard)이 맡은 단위의 실패 기록 (failure.json, 실패 기록, pair_result.json 종료 코드 1이나 3). [설명]."""
    out = []
    for f, s in units:
        runs = {}
        for m in models:
            p = run_dir_of(group_dir, f, s, m) / T.FAILURE
            fail = (_read_json(p) or {"where": "읽을 수 없는 failure.json"}) if p.exists() else None
            runs[m] = {"failure": fail, "verify": {"state": "missing"}}
        fails, _ = failure_sources(group_dir, f, s, runs, models)
        out += [f"fold {f} seed {s}: {x['detail']}" for x in fails]
    return out


def first_stop(plan, judgments, env_check):
    """시작 전에 멈출 이유. (종료 코드, 이유, 쌍, 자세히) 또는 None. 실패 기록이 가장 앞이다."""
    for p in plan:
        if judgments[p]["state"] == FAILED:
            return (EXIT_PAIR_FAILED, "실패 기록이 있는 쌍이 있어 시작하지 않는다 (다시 돌리지 않는다)", p,
                    "; ".join(judgments[p]["reasons"][:4]))
    if not env_check["ok"]:
        return EXIT_STOPPED, "환경이나 실행 기록이 서로 다르다", None, "; ".join(env_check["problems"][:6])
    for p in plan:
        if judgments[p]["state"] == BLOCKED:
            return EXIT_STOPPED, "이어 갈 수 없는 쌍이 있다", p, "; ".join(judgments[p]["reasons"][:4])
    return None


def check_disk(paths, min_free=MIN_FREE_BYTES):
    for p in paths:
        q = Path(p)
        while not q.exists():
            q = q.parent
        free = shutil.disk_usage(q).free
        if free < min_free:
            raise StartError(f"{p}의 여유 공간 {free / 2 ** 30:.2f} GB가 {min_free / 2 ** 30:.2f} GB(stage4.min_free_bytes)보다 "
                             "작다. 쌍을 시작하지 않는다")


def run_one_pair(ctx, fold, seed, j, run_command):
    """쌍 하나를 끝까지 (학습, 확인). (종료 코드, 이유, 자세히) 또는 None(complete)."""
    args, group_dir, st = ctx["args"], ctx["group_dir"], ctx["status"]
    acts = st.obj["invocation"]["actions"]
    if j["state"] in (NOT_STARTED, INTERRUPTED):
        check_disk([ctx["runs_dir"]] + ([args.export_dir] if args.export_dir else []), ctx["min_free"])
        resume = j["state"] == INTERRUPTED
        before = set(_pair_results(group_dir, fold, seed))
        argv = pair_argv(args, ctx["runs_dir"], fold, seed, resume, ctx["timeout"])
        act = {"fold_id": fold, "seed": seed, "action": "run_pair_resume" if resume else "run_pair", "argv": argv,
               "started_at": _now()}
        acts.append(act)
        st.write()
        say(f"---- fold {fold} seed {seed}: run_pair.py{' --resume' if resume else ''} "
            f"(시간 상한 {ctx['timeout']:g}초) ----")
        t0 = time.monotonic()
        try:
            code = run_command("run_pair", argv)
        finally:
            act.update(ended_at=_now(), seconds=time.monotonic() - t0)
        new = sorted(set(_pair_results(group_dir, fold, seed)) - before)
        res = _read_json(new[-1]) if new else None
        act.update(exit_code=code, pair_result=str(new[-1]) if new else None)
        st.write()
        if code == RP.EXIT_INTERRUPTED:
            raise KeyboardInterrupt
        if code == RP.EXIT_PRECHECK:
            return EXIT_STOPPED, "run_pair.py가 시작 전 검사에서 멈췄다 (학습 프로세스를 띄우지 않았다)", None
        if code != RP.EXIT_OK:
            reason = _pair_result_text(res) if res else f"run_pair.py 종료 코드 {code} (pair_result.json 없음)"
            write_failure(group_dir, args.run_group, fold, seed, "run_pair", reason,
                          {"exit_code": code, "pair_result": str(new[-1]) if new else None})
            return EXIT_PAIR_FAILED, reason, None
        j = judge_pair(group_dir, fold, seed, ctx["epochs"], ctx["cfg_bytes"], ctx["models"])
    if j["state"] == NEEDS_VERIFY:
        for m in j["verify_needed"]:
            d = run_dir_of(group_dir, fold, seed, m)
            argv = verify_argv(args, d, args.devices[ctx["models"].index(m)])
            act = {"fold_id": fold, "seed": seed, "action": f"verify_{m}", "argv": argv, "started_at": _now()}
            acts.append(act)
            say(f"---- fold {fold} seed {seed}: verify_checkpoint.py {m} ----")
            t0 = time.monotonic()
            try:
                code = run_command("verify", argv)
            finally:
                act.update(ended_at=_now(), seconds=time.monotonic() - t0)
            act["exit_code"] = code
            st.write()
            if code == VC.EXIT_NOT_STARTED:
                return EXIT_STOPPED, f"verify_checkpoint.py가 모델 {m}의 확인을 시작하지 못했다 (종료 코드 2)", None
            if code == EXIT_INTERRUPTED:
                raise KeyboardInterrupt
            if code != VC.EXIT_PASS:
                reason = f"모델 {m}의 best 체크포인트 확인(verify_checkpoint.py)이 종료 코드 {code}로 끝났다"
                write_failure(group_dir, args.run_group, fold, seed, "verify", reason, {"model": m, "exit_code": code})
                return EXIT_PAIR_FAILED, reason, None
        j = judge_pair(group_dir, fold, seed, ctx["epochs"], ctx["cfg_bytes"], ctx["models"])
    if j["state"] != COMPLETE:
        reason = f"학습과 확인 뒤에도 complete가 아니다 (상태 {j['state']})"
        write_failure(group_dir, args.run_group, fold, seed, "not_complete", reason, {"reasons": j["reasons"]})
        return EXIT_PAIR_FAILED, reason, "; ".join(j["reasons"][:4])
    env = environment_check(group_run_metas(group_dir), ctx["current"], ctx["plan_all"], ctx["required_records"],
                            ctx["models"])
    st.obj["environment"]["check"] = env
    if not env["ok"]:
        reason = "쌍을 돌린 뒤 환경 대조가 어긋났다"
        write_failure(group_dir, args.run_group, fold, seed, "environment", reason, {"problems": env["problems"]})
        return EXIT_PAIR_FAILED, reason, "; ".join(env["problems"][:6])
    return None


def main(argv=None, *, run_command=None, probe_environment=None):
    """종료 코드를 돌려준다. run_command(종류, 인자 목록) -> 종료 코드와 probe_environment(cfg, cfg_bytes, runs_dir)는
    테스트 전용이다 (명령행에는 없다. 주지 않으면 current_environment가 --devices의 장치 이름도 읽는다)."""
    argv = list(sys.argv[1:] if argv is None else argv)
    args = build_parser().parse_args(argv)
    run_command = run_command or default_run_command
    cfg_path = Path(args.config).resolve()
    try:
        cfg, cfg_bytes = T.read_config(cfg_path)
        T.check_train_config(cfg)
        T.check_args(argparse.Namespace(fold=0, seed=cfg["training"]["seeds"][0], run_group=args.run_group,
                                        stop_after_epoch=None, smoke_steps=None, resume=False,
                                        allow_commit_change=False, num_workers=None), cfg)
        records = T.parse_records(args.record)
        check_required_records(args.require_record, records)
        timeout = pair_timeout(cfg)
        min_free = min_free_bytes(cfg)
        models = RP.MODEL_SETS[args.models]
        e1_models = (cfg.get("e1") or {}).get("models")
        if e1_models is not None and set(models) - set(e1_models):
            raise StartError(f"설정의 e1.models {e1_models} 밖의 모델은 돌리지 않는다 (--models {args.models})")
        shard = parse_shard(args.shard)
        if shard != (1, 1) and args.import_from:
            raise StartError("--shard와 --import-from은 함께 쓰지 않는다 (조각 프로세스가 같은 폴더에 동시에 복사하지 않게)")
        check_devices(args.devices, args.dry_run, models)
        runs_dir = T.resolve_runs_dir(cfg, args.runs_dir)
        group_dir = runs_dir / args.run_group
        check_paths(runs_dir, group_dir, args.export_dir)
    except (T.RunError, StartError, OSError, KeyError) as e:
        say(f"오류 (시작하지 않았다): {e}")
        return EXIT_STOPPED
    plan_all, epochs = build_plan(cfg), cfg["training"]["epochs"]
    plan = shard_plan(plan_all, shard)
    foreign = [p for p in plan_all if p not in plan]  # 다른 조각이 맡은 단위 (조각이 없으면 비었다)
    if probe_environment is None:
        current = current_environment(cfg, cfg_bytes, runs_dir, devices=args.devices)
    else:
        current = probe_environment(cfg, cfg_bytes, runs_dir)
    current = {**current, "records": records}  # 이번 실행이 run_pair.py로 넘길 --record (세션의 external과 대조)
    required = tuple(args.require_record)
    st = Status(args, argv, cfg_path, cfg_bytes, cfg, timeout, runs_dir, group_dir, plan, current, models, shard)
    st.obj["config"]["min_free_bytes"] = min_free
    say(f"run group {args.run_group}, 실행 기록 {group_dir}, 설정 {cfg_path} (sha256 {sha256_bytes(cfg_bytes)[:12]}), "
        f"epoch {epochs}, 쌍 {len(plan)}개" + (" [dry-run: 아무것도 실행, 복사, 기록하지 않는다]" if args.dry_run else ""))
    if models != MODELS or shard != (1, 1):
        say(f"모델 {''.join(models)}, 장치 {' '.join(args.devices)}, 조각 {shard[0]}/{shard[1]} "
            f"(전체 계획 {len(plan_all)}개 가운데 {len(plan)}개)")
    ctx = {"args": args, "runs_dir": runs_dir, "group_dir": group_dir, "epochs": epochs, "cfg_bytes": cfg_bytes,
           "timeout": timeout, "current": current, "plan": plan, "plan_all": plan_all, "status": st,
           "required_records": required, "models": models, "min_free": min_free}
    judgments = {}
    try:
        if args.import_from:
            try:
                ip = plan_import(args.import_from, args.run_group, runs_dir)
                metas = {**group_run_metas(group_dir), **ip["candidate_metas"]}
                pre = environment_check(metas, current, plan_all, required, models)
                say(f"가져오기 계획: 복사 {len(ip['copy'])}개 ({ip['bytes'] / 2 ** 20:.1f} MB), 이미 같은 파일 "
                    f"{len(ip['same'])}개, 이 세션에서 바뀐 파일 {len(ip['superseded'])}개, 뺀 파일 {len(ip['excluded'])}개"
                    + (f", manifest 없는 zip {ip['ignored_zips']}" if ip["ignored_zips"] else ""))
                st.obj["invocation"]["import"] = {"sources": ip["sources"], "planned_copy": len(ip["copy"]),
                                                  "planned_bytes": ip["bytes"], "same": len(ip["same"]),
                                                  "superseded": ip["superseded"], "ignored_zips": ip["ignored_zips"]}
                if not pre["ok"]:
                    show_environment(pre, current)
                    raise StartError("가져올 기록과 지금 환경(또는 기존 기록)이 다르다. 아무것도 복사하지 않았다")
                if not args.dry_run:
                    res = apply_import(ip, runs_dir, group_dir)
                    st.obj["invocation"]["import"]["result"] = res
                    say(f"가져왔다: {res['copied']}개 ({res['bytes'] / 2 ** 20:.1f} MB)")
                else:
                    say("dry-run이라 복사하지 않았다. 아래 쌍별 상태는 가져오기 전 RUNS_DIR의 기록이다")
                    hints = import_failure_hints(ip)
                    if hints:
                        return st.finish(EXIT_PAIR_FAILED, "가져올 기록에 실패 기록이 있다. 가져오면 시작하지 않는다",
                                         None, "; ".join(hints[:6]))
            except StartError as e:
                st.obj["invocation"]["import"] = {**(st.obj["invocation"]["import"] or {}), "error": str(e)}
                return st.finish(EXIT_STOPPED, "가져오기에서 멈췄다", None, str(e))
        judgments = judge_all(group_dir, plan, epochs, cfg_bytes, models)
        env = environment_check(group_run_metas(group_dir), current, plan_all, required, models)
        show_environment(env, current)
        show_plan(plan, judgments, timeout)
        note = "" if "min_free_bytes" in (cfg.get("stage4") or {}) else ", 설정에 없어 기본값"
        say(f"쌍을 시작하기 전 여유 공간 하한 {min_free / 2 ** 30:.2f} GB (stage4.min_free_bytes{note})")
        st.update(judgments, plan, group_dir, env)
        stop = first_stop(plan, judgments, env)
        if not args.dry_run:
            try:
                st.obj["invocation"]["exports"] += export_pending(group_dir, args.run_group, args.export_dir,
                                                                  judgments, st.environment(), models, min_free)
            except StartError as e:
                return st.finish(EXIT_STOPPED, "내보내기에서 멈췄다", None, str(e))
        if stop is not None:
            return st.finish(*stop)
        other = foreign_failures(group_dir, foreign, models)
        if other:
            return st.finish(EXIT_PAIR_FAILED, "다른 조각의 단위에 실패 기록이 있어 시작하지 않는다", None,
                             "; ".join(other[:4]))
        if args.dry_run:
            t = timing(group_dir, plan, judgments, models)
            if t["estimate_seconds_left"] is not None:
                say(f"남은 쌍 {t['pairs_left']}개, 끝난 쌍의 평균으로 어림하면 약 {t['estimate_seconds_left'] / 60:.0f}분")
            return st.finish(EXIT_OK, "dry-run: 시작 전 검사에서 멈출 이유가 없다")
        if args.export_dir is None:
            say("--export-dir가 없어 내보내지 않는다")
        for p in plan:
            if judgments[p]["state"] == COMPLETE:
                continue
            other = foreign_failures(group_dir, foreign, models)
            if other:
                return st.finish(EXIT_PAIR_FAILED, "다른 조각의 단위에 실패 기록이 생겨 다음 단위를 시작하지 않는다", p,
                                 "; ".join(other[:4]))
            try:
                outcome = run_one_pair(ctx, p[0], p[1], judgments[p], run_command)
            except StartError as e:
                outcome = (EXIT_STOPPED, str(e), None)
            judgments[p] = judge_pair(group_dir, p[0], p[1], epochs, cfg_bytes, models)
            st.update(judgments, plan, group_dir)
            try:
                st.obj["invocation"]["exports"] += export_pending(group_dir, args.run_group, args.export_dir,
                                                                  judgments, st.environment(), models, min_free)
            except StartError as e:
                return st.finish(EXIT_STOPPED, "내보내기에서 멈췄다", p, str(e))
            if outcome is not None:
                return st.finish(outcome[0], outcome[1], p, outcome[2])
            say(f"fold {p[0]} seed {p[1]}: complete")
        st.update(judgments, plan, group_dir)
        return st.finish(EXIT_OK, f"모든 쌍({len(plan)}개)이 complete다")
    except KeyboardInterrupt:
        if judgments:
            judgments = judge_all(group_dir, plan, epochs, cfg_bytes, models)
            st.update(judgments, plan, group_dir)
        return st.finish(EXIT_INTERRUPTED, "Ctrl-C로 멈췄다. 진행 중이던 쌍은 다음 실행에서 이어 간다")


if __name__ == "__main__":
    sys.exit(main())
