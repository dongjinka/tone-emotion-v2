"""CREMA-D 음성 단독 soft label 생성, 검증 (design.md 2절, 10절 단계 0).

규칙과 파일 형식은 src/soft_labels.py 머리말에 있다. 원본 데이터와 manifest는 읽기만 한다.

사용법 (저장소 루트에서)
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run python scripts/build_soft_labels.py
      검증만 한다. 원본에서 다시 계산한 내용이 manifests/soft_labels.csv, soft_labels_meta.json과 바이트 단위로 같은지
      본다. 하나라도 없거나 다르면 종료 코드 1.
  ... --write
      파일이 없을 때만 쓴다. 같은 내용이 이미 있으면 넘어가고, 내용이 다른 파일이 하나라도 있으면 아무것도 쓰지 않고
      실패한다 (덮어쓰지 않는다).
  --source, --manifest, --manifest-meta, --out-dir는 시험용 (기본: 데이터 루트의 원본, 설정의 manifest 경로).
"""
import os

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src.config import DEFAULT_CONFIG, data_root, load_config, repo_path, write_or_check  # noqa: E402
from src.soft_labels import SOURCE_REL, SoftLabelError, build  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description="CREMA-D 음성 단독 soft label 생성, 검증")
    ap.add_argument("--write", action="store_true", help="없는 파일만 쓴다. 내용이 다른 파일이 있으면 실패")
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    ap.add_argument("--source", type=Path, default=None, help=f"원본 (기본: 데이터 루트/{SOURCE_REL})")
    ap.add_argument("--manifest", type=Path, default=None, help="manifest csv (기본: 설정의 data.manifest)")
    ap.add_argument("--manifest-meta", type=Path, default=None, help="manifest_meta.json (기본: 설정의 data.manifest_meta)")
    ap.add_argument("--out-dir", type=Path, default=None,
                    help="출력 위치 (기본: 설정의 data.soft_labels가 있는 폴더). 파일 이름은 설정 값을 따른다")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    source = args.source or data_root(cfg) / SOURCE_REL
    manifest = args.manifest or repo_path(cfg["data"]["manifest"])
    mmeta = args.manifest_meta or repo_path(cfg["data"]["manifest_meta"])
    csv_path = repo_path(cfg["data"]["soft_labels"])
    meta_path = repo_path(cfg["data"]["soft_labels_meta"])
    if args.out_dir is not None:
        csv_path, meta_path = args.out_dir / csv_path.name, args.out_dir / meta_path.name
    try:
        csv_bytes, meta_bytes, meta = build(source, manifest, mmeta, cfg["labels"]["codes"],
                                            manifest_rel=cfg["data"]["manifest"] if args.manifest is None
                                            else Path(manifest).name)
    except (SoftLabelError, FileNotFoundError, KeyError) as e:
        print(f"FAIL {type(e).__name__}: {e}")
        return 1
    files = {csv_path: csv_bytes, meta_path: meta_bytes}
    if args.write:
        try:
            done = write_or_check(files)
        except FileExistsError as e:
            print(f"FAIL {e}")
            return 1
        for p, wrote in done.items():
            print(("씀: " if wrote else "이미 같은 내용이 있어 쓰지 않았다: ") + str(p))
        ok = True
    else:
        ok = True
        for p, b in files.items():
            same = p.is_file() and p.read_bytes() == b
            ok &= same
            print("PASS" if same else "FAIL", f"[재계산 대조] {p}:",
                  "다시 계산한 내용과 바이트 단위로 같다" if same else ("없음" if not p.is_file() else "바이트 다름"))
    print(json.dumps(meta["counts"], ensure_ascii=False, indent=1))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
