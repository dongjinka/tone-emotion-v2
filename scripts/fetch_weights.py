"""E3 사전학습 가중치(Hugging Face) 내려받기와 확인 (docs/design.md 14.3절, 14.4절). 학습하지 않는다.

고정 값과 규칙은 src/pretrained_hf.py에 있다: 저장소, revision, 파일마다 크기와 sha256. 받는 곳은 환경변수 HF_WEIGHTS_DIR,
없으면 outputs/weights/ (.gitignore). 모델마다 하위 폴더 <키>/에 둔다.

동작
  기본      없는 파일만 https://huggingface.co/<저장소>/resolve/<revision>/<파일>에서 임시 파일로 받아 크기와 sha256을
            대조한 뒤 이름을 바꾸고, 모든 파일을 다시 대조한다. 이미 있는 파일은 덮어쓰지 않고 대조만 한다. 첫 오류에서 멈춘다.
  --check   내려받지 않고 대조만 한다. 모든 파일을 보고 하나라도 없거나 다르면 종료 코드 1.
  --only    키 하나만 (wavlm_base_plus, ast_audioset). 없으면 모두.
  --json    마지막에 확인 기록(파일마다 크기와 sha256)을 JSON 한 줄로 표준 출력에 쓴다. 다른 출력은 표준 오류로 보낸다
            (scripts/remote/setup.sh가 환경 기록에 넣는다).
출력에는 주소, 경로, 크기, sha256만 있다. 인증 정보를 쓰지 않는다.

종료 코드: 0 모두 고정 값과 같다, 1 없거나 다르거나 내려받기 실패, 2 인자 오류.

사용법 (저장소 루트에서)
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run python scripts/fetch_weights.py
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run python scripts/fetch_weights.py --check [--only wavlm_base_plus]
"""
import argparse
import sys
from functools import partial
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src import pretrained_hf as P  # noqa: E402


def build_parser():
    ap = argparse.ArgumentParser(description="E3 사전학습 가중치(Hugging Face) 내려받기와 sha256 대조")
    ap.add_argument("--only", choices=sorted(P.REGISTRY), help="키 하나만 (없으면 모두)")
    ap.add_argument("--check", action="store_true", help="내려받지 않고 대조만 한다")
    ap.add_argument("--json", action="store_true", help="확인 기록을 JSON 한 줄로 표준 출력에 쓴다 (다른 출력은 표준 오류)")
    return ap


def check_all(keys, log):
    """모든 파일을 대조해 보고한다. (기록 목록, 문제 수)."""
    records, bad = [], 0
    for key in keys:
        model = P.REGISTRY[key]
        d = P.model_dir(model)
        files = {}
        for pf in model.files:
            status, size, digest = P.check_file(d / pf.name, pf)
            log(("OK    " if status == "ok" else "FAIL  ") + P.describe(status, d / pf.name, pf, size, digest))
            if status == "ok":
                files[pf.name] = {"size": size, "sha256": digest}
            else:
                bad += 1
        if d.is_dir():
            extra = P.unexpected_entries(model, d)
            if extra:
                log(f"FAIL  {d}에 고정하지 않은 항목이 있다: {', '.join(extra)}")
                bad += 1
        if len(files) == len(model.files):
            records.append({"key": model.key, "repo": model.repo, "revision": model.revision,
                            "dir": str(d.resolve()), "files": files})
    return records, bad


def main(argv=None):
    args = build_parser().parse_args(argv)
    out = sys.stderr if args.json else sys.stdout
    log = partial(print, file=out, flush=True)
    keys = [args.only] if args.only else list(P.REGISTRY)
    log(f"가중치 폴더 {P.weights_root().resolve()} (환경변수 {P.ENV_DIR}), 키 {', '.join(keys)}")
    if not args.check:
        try:
            for key in keys:
                P.fetch(key, log=log)
        except (P.WeightsError, OSError) as e:
            log(f"멈춤: {e}")
            return 1
    records, bad = check_all(keys, log)
    if bad:
        log(f"멈춤: 고정 값과 다르거나 없는 항목 {bad}개")
        return 1
    log(f"모두 고정 값과 같다 ({sum(len(r['files']) for r in records)}개 파일)")
    if args.json:
        print(P.record_json(records), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
