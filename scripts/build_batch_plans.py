"""fold와 seed별 batch plan 생성, 검증 (v1에서 가져와 고정한 plan, docs/design.md 2절, 5절).

manifests/의 manifest와 fold 파일만 읽어 fold의 train clip으로 speaker-aware batch plan을 만든다 (src/batch_sampler.py).
fold와 seed마다 fold{f}_seed{s}.npy와 fold{f}_seed{s}.json 한 쌍이며 모델 A와 B, 조건 P1과 P2가 같은 파일을 읽는다.
plan 파일의 epoch 수는 설정의 sampler.plan_epochs(45, v1에서 만든 그대로)이고 학습은 앞 training.epochs(20)개만 쓴다.
plan meta의 rules 문장("epochs = training.epochs")은 v1에서 plan을 만들 때의 문장이라 바이트 대조를 위해 그대로 둔다.
화자 선택 규칙은 설정의 sampler.speaker_order(와 speaker_band_width)다.
캐시와 원본 WAV는 읽지 않는다.

사용법
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run python scripts/build_batch_plans.py [--out DIR] [--seeds S ...]
      검증만 한다. --seeds가 없으면 DIR에 있는 plan 전부를, 있으면 그 seed의 plan을 다시 계산해 바이트 단위로 같은지 보고
      src.batch_sampler.load_batch_plan으로 읽어 다시 검사한다. 하나라도 다르거나 없으면 종료 코드 1.
  ... --write [--seeds S ...]
      plan을 모두 계산한 뒤 없는 파일만 쓴다. 같은 내용이 이미 있으면 넘어가고, 내용이 다른 파일이 하나라도 있거나
      중단 기준을 채우지 못한 plan이 하나라도 있으면 아무것도 쓰지 않고 실패한다 (덮어쓰지 않는다).
  --out DIR     출력 위치 (기본: 설정의 sampler.batch_plans_dir). 시험용.
  --folds F ... fold 일부만 (기본: 전부).
  --speaker-order {reuse_aware,least_exposed}
      설정의 sampler.speaker_order를 이 값으로 바꿔 쓴다 (보존용 plan을 만들고 검증하는 용도). 설정과 다른 규칙이면
      --out이 반드시 있어야 하고 --out이 설정의 sampler.batch_plans_dir와 같은 폴더면 실패한다 (쓰기와 검증 둘 다).
      학습이 읽는 폴더에 다른 규칙의 plan이 들어가지 않게 하려는 것이다.
seed: --write에서 --seeds가 없으면 설정의 training.seeds를 쓴다. 검증 모드에서 --seeds가 없으면
DIR에 있는 plan 전부를 본다.
"""
import os

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import argparse  # noqa: E402
import re  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src.batch_sampler import SPEAKER_ORDERS, build_batch_plan, load_batch_plan, sampler_settings  # noqa: E402
from src.config import DEFAULT_CONFIG, load_config, repo_path, set_cpu_threads, write_or_check  # noqa: E402
from src.dataset import load_folds, load_manifest  # noqa: E402

NAME_RE = re.compile(r"^fold(\d+)_seed(\d+)\.(npy|json)$")


def nonneg_int(v):
    n = int(v)
    if n < 0:
        raise argparse.ArgumentTypeError(f"0 이상의 정수여야 한다: {v}")
    return n


def existing_plans(out_dir):
    """DIR에 있는 plan (fold, seed) 목록과 짝이 맞지 않거나 이름 규칙에 맞지 않는 파일.

    점으로 시작하는 이름(.DS_Store 등)은 운영체제가 만드는 파일로 보고 건너뛴다.
    """
    found, odd = {}, []
    if out_dir.is_dir():
        for p in sorted(out_dir.iterdir()):
            if p.name.startswith("."):
                continue
            m = NAME_RE.match(p.name)
            if not m:
                odd.append(p.name)
                continue
            found.setdefault((int(m[1]), int(m[2])), set()).add(m[3])
    pairs = sorted(k for k, v in found.items() if v == {"npy", "json"})
    for (f, s), v in sorted(found.items()):
        if v != {"npy", "json"}:
            odd += [f"fold{f}_seed{s}.{ext} (짝 없음)" for ext in sorted(v)]
    return pairs, odd


def config_seeds(cfg):
    """설정의 training.seeds. 중복 없는 0 이상의 정수 목록이 아니면 실패한다."""
    seeds = cfg["training"].get("seeds")
    ok = (isinstance(seeds, list) and len(seeds) > 0
          and all(isinstance(s, int) and not isinstance(s, bool) and s >= 0 for s in seeds)
          and len(set(seeds)) == len(seeds))
    if not ok:
        sys.exit(f"FAIL 설정의 training.seeds는 중복 없는 0 이상의 정수 목록이어야 한다: {seeds!r}")
    return seeds


def apply_speaker_order(cfg, order, out):
    """--speaker-order를 설정 사본에 반영한다.

    설정의 sampler.speaker_order와 다른 규칙이면 --out이 있어야 하고 그 폴더가 설정의 sampler.batch_plans_dir와 달라야 한다.
    학습이 읽는 폴더에 다른 규칙의 plan이 들어가거나 그 폴더를 다른 규칙으로 검증하지 않게 하려는 것이다.
    """
    if order is None:
        return
    if order != cfg["sampler"].get("speaker_order"):
        if out is None:
            sys.exit(f"FAIL --speaker-order {order}가 설정의 sampler.speaker_order "
                     f"{cfg['sampler'].get('speaker_order')}와 다르면 --out이 필요하다")
        if out.resolve() == repo_path(cfg["sampler"]["batch_plans_dir"]).resolve():
            sys.exit(f"FAIL --speaker-order {order}가 설정과 다르므로 학습이 읽는 폴더(sampler.batch_plans_dir) "
                     f"{out.resolve()}를 --out으로 쓸 수 없다")
    cfg["sampler"]["speaker_order"] = order


def target_key(cfg):
    """목표 구성의 config_share 키 (예: 6x4). 설정의 n_speakers와 n_emotions에서 만든다."""
    return f"{cfg['sampler']['n_speakers']}x{cfg['sampler']['n_emotions']}"


def row(plan, key, build_secs, check_secs):
    s = plan.meta["stats"]
    exp = " ".join(f"{v:.3f}" for v in s["class_exposure_share"].values())
    return (f"  {plan.fold_id:>4} {plan.seed:>6} {plan.epochs:>3} {plan.steps_per_epoch:>4} {s['n_batches']:>6} "
            f"{s['config_share'].get(key, 0.0):>6.3f} {s['share_batch_size_ge_stop_min']:>6.3f} "
            f"{s['valid_anchor_fraction_min']:>6.3f} {s['mean_positive_count']:>5.2f} {s['mean_negative_count']:>5.2f} "
            f"{s['coverage_mean']:.3f} ({s['coverage_min']:.3f}~{s['coverage_max']:.3f}) {s['n_never_drawn']:>5} "
            f"[{exp}] {len(plan.data_bytes) / 1024:>6.1f} {len(plan.meta_bytes) / 1024:>5.1f} "
            f"{build_secs:>5.2f} {check_secs:>5.2f}")


def header(cfg, class_names):
    ge = f">={cfg['sampler']['stop_min_batch_size']}"
    return (f"  fold   seed  ep step batch {target_key(cfg):>5} {ge:>5} 유효min   |P|   |N| coverage 평균 (min~max) "
            f"미추출 [클래스 노출 {' '.join(class_names)}] npy KB json KB 생성초 읽기검사초")


def build_all(cfg, manifest, folds, targets):
    """[(plan, 생성 초)]. 하나라도 실패하면 (None, 메시지)."""
    plans = []
    for f, s in targets:
        t = time.time()
        try:
            plan = build_batch_plan(cfg, manifest, folds[f], s)
        except Exception as e:  # noqa: BLE001  중단 기준 미달, 구성 불가 등
            return None, f"fold {f}, seed {s}: {type(e).__name__}: {e}"
        plans.append((plan, time.time() - t))
    return plans, ""


def main():
    ap = argparse.ArgumentParser(description="fold와 seed별 batch plan 생성, 검증")
    ap.add_argument("--write", action="store_true", help="없는 plan만 쓴다. 내용이 다른 파일이 있으면 실패")
    ap.add_argument("--seeds", type=nonneg_int, nargs="+", default=None,
                    help="학습 seed (기본: --write는 설정의 training.seeds, 검증은 DIR에 있는 plan 전부)")
    ap.add_argument("--folds", type=nonneg_int, nargs="+", default=None, help="fold 일부 (기본: 전부)")
    ap.add_argument("--out", type=Path, default=None, help="출력 위치 (기본: 설정의 sampler.batch_plans_dir)")
    ap.add_argument("--speaker-order", choices=SPEAKER_ORDERS, default=None,
                    help="설정의 sampler.speaker_order를 바꿔 쓴다. 설정과 다르면 --out이 필요하다 (보존용 plan)")
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = ap.parse_args()
    set_cpu_threads(1)
    cfg = load_config(args.config)
    apply_speaker_order(cfg, args.speaker_order, args.out)
    try:
        settings = sampler_settings(cfg)
    except ValueError as e:
        sys.exit(f"FAIL {e}")
    out = (args.out or repo_path(cfg["sampler"]["batch_plans_dir"])).resolve()
    manifest = load_manifest(cfg)
    folds = {f.fold_id: f for f in load_folds(cfg, manifest)}
    fold_ids = sorted(set(args.folds)) if args.folds else sorted(folds)
    unknown = [f for f in fold_ids if f not in folds]
    if unknown:
        sys.exit(f"FAIL 없는 fold: {unknown}")

    results = []
    if args.write:
        seeds = args.seeds or config_seeds(cfg)
        targets = [(f, s) for f in fold_ids for s in sorted(set(seeds))]
        plans, err = build_all(cfg, manifest, folds, targets)
        if plans is None:
            sys.exit(f"FAIL {err}\n아무것도 쓰지 않았다.")
        files = {p: b for plan, _ in plans for p, b in plan.files(out).items()}
        try:
            done = write_or_check(files)
        except FileExistsError as e:
            sys.exit(f"FAIL {e}")
        for p, wrote in done.items():
            print(("씀: " if wrote else "이미 같은 내용이 있어 쓰지 않았다: ") + str(p))
    else:
        if args.seeds:
            targets = [(f, s) for f in fold_ids for s in sorted(set(args.seeds))]
        else:
            pairs, odd = existing_plans(out)
            for name in odd:
                print("FAIL [검증] 이름 규칙에 맞지 않거나 짝이 없는 파일:", out / name)
                results.append(False)
            # manifest에 없는 fold의 plan은 --folds와 상관없이 실패로 센다. --folds로 고르지 않은 fold만 건너뛴다.
            for f, s in pairs:
                if f not in folds:
                    print(f"FAIL [검증] manifest에 없는 fold의 plan: {out / f'fold{f}_seed{s}'}.npy, .json")
                    results.append(False)
            targets = [(f, s) for f, s in pairs if f in fold_ids]
            if not targets:
                sys.exit(f"FAIL {out}에 검증할 plan이 없다")
        plans, err = build_all(cfg, manifest, folds, targets)
        if plans is None:
            sys.exit(f"FAIL [검증] 다시 계산하지 못했다. {err}")

    # 두 검사를 따로 출력한다. [재계산 대조]는 같은 플랫폼의 결정성(바이트 단위), [읽기 검사]는 학습 코드가 쓰는
    # load_batch_plan이다 (다른 플랫폼에서도 통과해야 하는 검사).
    checks = []
    for plan, _ in plans:
        tag = f"fold {plan.fold_id}, seed {plan.seed}"
        problems = []
        for p, b in plan.files(out).items():
            if not p.is_file():
                problems.append(f"{p.name} 없음")
            elif p.read_bytes() != b:
                problems.append(f"{p.name} 바이트 다름")
        same = not problems
        print("PASS" if same else "FAIL", f"[재계산 대조] {tag}:",
              "다시 계산한 내용과 바이트 단위로 같다" if same else ", ".join(problems))
        t = time.time()
        if all(p.is_file() for p in plan.files(out)):
            try:
                load_batch_plan(out, cfg, manifest, folds[plan.fold_id], plan.seed)
                read_ok, detail = True, "통과"
            except Exception as e:  # noqa: BLE001
                read_ok, detail = False, f"{type(e).__name__}: {e}"
        else:
            read_ok, detail = False, "파일이 없어 읽지 못했다"
        checks.append(time.time() - t)
        print("PASS" if read_ok else "FAIL", f"[읽기 검사] {tag}:", detail)
        results += [same, read_ok]

    print(f"\n출력 위치 {out}")
    print(f"화자 선택 규칙: speaker_order {settings['speaker_order']}, "
          f"speaker_band_width {settings['speaker_band_width']}")
    print(header(cfg, list(plans[0][0].meta["stats"]["class_exposure_share"])))
    key = target_key(cfg)
    for (plan, secs), check_secs in zip(plans, checks):
        print(row(plan, key, secs, check_secs))
    print(f"{sum(results)}/{len(results)} 통과")
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
