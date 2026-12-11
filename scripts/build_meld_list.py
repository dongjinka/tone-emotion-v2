"""MELD test 평가 목록 생성과 검증 (docs/design.md 8절 보조 평가).

기준: docs/design.md 2절(고정 파일 sha256), 8절(MELD 2,294개, 앞 4.5초), 9절(누수 방지).
CREMA-D에서 학습한 모델을 fine-tuning 없이 적용할 MELD test 발화 목록을 만든다. MELD로는 아무것도 학습하거나 고르지 않는다.

입력 (읽기만)
  데이터 루트(DATA_ROOT, 기본 ../data)의 MELD/labels/test_sent_emo.csv (Dialogue_ID, Utterance_ID, Speaker, Emotion 열만 쓴다)
  데이터 루트의 MELD/test_audio/dia{D}_utt{U}.wav (목록에 들어가는 파일만 연다. 폴더를 훑지 않는다)
  splits/meld_test_sha256.txt, splits/exclusions_meld_test.csv
  MELD train과 dev의 라벨과 오디오, splits/counts.json(legacy)은 열지 않는다.
규칙
  1. test_sent_emo.csv의 행마다 파일 이름은 dia{Dialogue_ID}_utt{Utterance_ID}.wav다. 행이 sha256 목록과 1:1이어야 한다.
  2. 라벨 매핑은 설정의 evaluation.meld_label_map이다 (anger, disgust, fear, joy -> happiness, neutral, sadness.
     scripts/validate_data.py의 MELD_MAP과 같아야 한다). label_id는 설정의 labels.class_names 순서다.
     evaluation.meld_excluded_labels(surprise)는 라벨 공간 밖이라 뺀다. 그 밖의 라벨이 나오면 멈춘다.
  3. splits/exclusions_meld_test.csv의 파일(무음, 과도한 길이, 같은 오디오 묶음 전체)을 뺀다.
  4. 남은 WAV의 sha256이 splits/meld_test_sha256.txt와 같아야 하고 형식이 설정의 audio(16 kHz, mono, 16-bit)와 같아야 한다.
     목록 안에 sha256 중복이 없어야 한다.
  5. 순서는 Dialogue_ID, Utterance_ID의 숫자 순이다.
  6. 길이: 평가 때 설정의 evaluation.meld_max_seconds(4.5초, 2026-12-10 사용자 확정)를 넘는 발화는 앞에서부터 그만큼만
     쓴다 (CREMA-D와 같은 규칙). 잘리는 발화 수를 meta와 화면에 보고한다. 발화를 빼거나 다시 자르지 않는다.
기대값 (design.md 8절): 2,294개, neutral 1,242, happiness 393, anger 338, sadness 204, disgust 67, fear 50.
  다르면 아무것도 쓰지 않고 멈춘다.

산출물 (설정의 evaluation.meld_list, evaluation.meld_meta. 기본 manifests/)
  meld_test_eval_list.csv   clip_id, wav_path, dialogue_id, utterance_id, meld_speaker, meld_emotion, label_id, n_samples,
                            duration_sec (dialogue_id와 meld_speaker는 bootstrap 단위 후보로만 남긴다. 추론에 넣지 않는다)
  meld_test_eval_meta.json  입력 sha256, 규칙, 개수, 길이 요약, 산출물 sha256. 시각과 경로는 넣지 않는다
같은 입력이면 바이트 단위로 같다. 이 목록은 CREMA-D manifest처럼 한 번 만들어 고정한다 (다시 만들 이유가 생기면 사용자에게 묻는다).

사용법 (저장소 루트에서)
  python scripts/build_meld_list.py            검증만 한다 (기본). 다시 계산한 내용과 파일이 바이트 단위로 같은지 본다.
                                               파일이 없거나 다르면 종료 코드 1 (개수와 분포는 그래도 출력한다)
  python scripts/build_meld_list.py --write    두 파일이 모두 없을 때만 새로 만든다. 하나라도 있으면 덮어쓰지 않는다
"""
import argparse
import csv
import hashlib
import io
import json
import math
import sys
import wave
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

from src.config import DEFAULT_CONFIG, data_root, load_config, repo_path  # noqa: E402
from src.meld import MELD_LIST_COLUMNS, check_meld_length  # noqa: E402

LABEL_CSV = "MELD/labels/test_sent_emo.csv"     # 데이터 루트 기준
AUDIO_DIR = "MELD/test_audio"                    # 데이터 루트 기준
SHA_LIST = "splits/meld_test_sha256.txt"         # 저장소 기준
EXCLUSIONS = "splits/exclusions_meld_test.csv"   # 저장소 기준
COLUMNS = MELD_LIST_COLUMNS
ROUND_DIGITS = 6

# 기대값 (v1에서 확정, docs/design.md 8절)
N_LABEL_ROWS = 2610
N_EXCLUDED_LABEL = 281
N_FINAL = 2294
FINAL_CLASS_COUNTS = {"anger": 338, "disgust": 67, "fear": 50, "happiness": 393, "neutral": 1242, "sadness": 204}
SHORT_SECONDS = 0.5   # 보고용 (0.5초 미만 발화 수). 제외 기준이 아니다


class BuildError(RuntimeError):
    """생성 조건을 어겼다. 아무것도 쓰지 않는다."""


def ensure(name, cond, detail=""):
    if not cond:
        raise BuildError(f"{name} {detail}".strip())
    print("PASS [생성]", name, detail)


def csv_bytes(header, rows):
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(header)
    w.writerows(rows)
    return buf.getvalue().encode("utf-8")


def json_bytes(obj):
    return (json.dumps(obj, ensure_ascii=False, indent=1) + "\n").encode("utf-8")


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def read_sha_list(path):
    """{파일 이름: sha256}. 줄 형식 'sha256  파일명.wav'."""
    out = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        h, name = line.split("  ", 1)
        if name in out or len(h) != 64:
            raise BuildError(f"{path}: 중복이나 형식 오류 {line!r}")
        out[name] = h
    return out


def read_exclusions(path):
    """{파일 이름: (emotion, rule)}."""
    with open(path, encoding="utf-8", newline="") as fp:
        rows = list(csv.DictReader(fp))
    out = {}
    for r in rows:
        if r["file"] in out:
            raise BuildError(f"{path}: 파일 {r['file']}가 두 번 있다")
        out[r["file"]] = (r["emotion"], r["rule"])
    return out


def read_labels(path):
    """[(dialogue_id, utterance_id, emotion, speaker)] 파일 순서. 다른 열(발화 문장, 시각 등)은 쓰지 않는다."""
    with open(path, encoding="utf-8", errors="replace", newline="") as fp:
        rows = list(csv.DictReader(fp))
    return [(int(r["Dialogue_ID"]), int(r["Utterance_ID"]), r["Emotion"], r["Speaker"]) for r in rows]


def check_label_map(cfg):
    """설정의 MELD 라벨 매핑이 6개 클래스에 1:1이고 scripts/validate_data.py의 MELD_MAP과 같은지. {MELD 라벨: label_id}."""
    ev, names = cfg["evaluation"], list(cfg["labels"]["class_names"])
    m = dict(ev["meld_label_map"])
    if sorted(m.values()) != sorted(names) or len(set(m.values())) != len(m):
        raise BuildError(f"evaluation.meld_label_map {m}이 labels.class_names {names}와 1:1이 아니다")
    if set(m) & set(ev["meld_excluded_labels"]):
        raise BuildError("evaluation.meld_label_map과 meld_excluded_labels가 겹친다")
    import validate_data  # scripts/. import만으로는 검증이 돌지 않는다
    if m != validate_data.MELD_MAP:
        raise BuildError(f"evaluation.meld_label_map {m}이 scripts/validate_data.py의 MELD_MAP {validate_data.MELD_MAP}과 다르다")
    return {k: names.index(v) for k, v in m.items()}


def meld_max_samples(cfg):
    """evaluation.meld_max_seconds를 샘플 수로. CREMA-D의 audio.max_samples와 같아야 한다 (모델 입력 451프레임이 같게)."""
    try:
        return check_meld_length(cfg)
    except ValueError as e:
        raise BuildError(str(e)) from e


def build(cfg, root, sha_list_path, exclusions_path):
    """(목록 csv 바이트, meta dict(산출물 sha256 제외), 요약). 조건을 어기면 BuildError."""
    a = cfg["audio"]
    want_fmt = (a["sample_rate"], a["channels"], a["sample_width"])
    label_of = check_label_map(cfg)
    excluded_labels = set(cfg["evaluation"]["meld_excluded_labels"])
    max_n = meld_max_samples(cfg)
    min_n = cfg["features"]["n_fft"] // 2 + 1  # LogMel이 받는 가장 짧은 파형 (reflect 패딩)

    label_path = Path(root) / LABEL_CSV
    labels = read_labels(label_path)
    sha = read_sha_list(sha_list_path)
    excl = read_exclusions(exclusions_path)
    keys = [(d, u) for d, u, _, _ in labels]
    names = [f"dia{d}_utt{u}.wav" for d, u in keys]
    ensure(f"라벨 행 {N_LABEL_ROWS:,}개, (Dialogue_ID, Utterance_ID) 중복 없음",
           len(labels) == N_LABEL_ROWS and len(set(keys)) == len(keys), f"({len(labels)}행)")
    ensure("라벨 행이 sha256 목록과 1:1", set(names) == set(sha) and len(names) == len(sha))
    emo = {n: e for n, (_, _, e, _) in zip(names, labels)}
    speaker = {n: s for n, (_, _, _, s) in zip(names, labels)}
    unknown = sorted({e for e in emo.values() if e not in label_of and e not in excluded_labels})
    ensure("라벨이 매핑 또는 제외 라벨 가운데 하나", not unknown, f"모르는 라벨 {unknown}" if unknown else "")
    ensure("제외 목록의 파일이 모두 라벨에 있고 감정이 라벨 파일과 같다",
           all(f in emo and emo[f] == e for f, (e, _) in excl.items()), f"({len(excl)}개)")

    out_of_space = [n for n in names if emo[n] in excluded_labels]
    ensure(f"라벨 공간 밖({', '.join(sorted(excluded_labels))}) {N_EXCLUDED_LABEL}개", len(out_of_space) == N_EXCLUDED_LABEL,
           f"({len(out_of_space)}개)")
    kept = sorted(((d, u) for (d, u), n in zip(keys, names) if emo[n] in label_of and n not in excl))
    defects_in_space = [n for n in excl if emo[n] in label_of]
    rows, sha_seen = [], Counter()
    for d, u in kept:
        name = f"dia{d}_utt{u}.wav"
        rel = f"{AUDIO_DIR}/{name}"
        b = (Path(root) / rel).read_bytes()
        digest = sha256_bytes(b)
        if digest != sha[name]:
            raise BuildError(f"{name}: sha256 {digest}가 {SHA_LIST}의 {sha[name]}와 다르다")
        with wave.open(io.BytesIO(b)) as w:
            fmt, n = (w.getframerate(), w.getnchannels(), w.getsampwidth()), w.getnframes()
        if fmt != want_fmt:
            raise BuildError(f"{name}: 형식 {fmt}가 설정 {want_fmt}와 다르다")
        sha_seen[digest] += 1
        rows.append([name[:-4], rel, d, u, speaker[name], emo[name], label_of[emo[name]], n,
                     repr(round(n / a["sample_rate"], ROUND_DIGITS))])
    ensure("목록 안에 sha256 중복 없음", all(v == 1 for v in sha_seen.values()))
    ensure(f"평가 목록 {N_FINAL:,}개", len(rows) == N_FINAL,
           f"({len(rows)}개 = 라벨 {len(labels)} - 라벨 공간 밖 {len(out_of_space)} - 결함 {len(defects_in_space)})")
    names_cls = list(cfg["labels"]["class_names"])
    cc = Counter(names_cls[r[6]] for r in rows)
    ensure("클래스별 개수", {k: cc[k] for k in names_cls} == FINAL_CLASS_COUNTS,
           "(" + ", ".join(f"{k} {cc[k]}" for k in names_cls) + ")")
    too_short = [r[0] for r in rows if r[7] < min_n]
    ensure(f"모든 발화가 {min_n} 샘플 이상 (log-mel의 reflect 패딩)", not too_short,
           f"짧은 발화 {len(too_short)}개 {too_short[:5]}" if too_short else "")

    ns = sorted(r[7] for r in rows)
    sr = a["sample_rate"]
    trunc = [r for r in rows if r[7] > max_n]
    short = [r for r in rows if r[7] < SHORT_SECONDS * sr]

    def q(p):  # 선형 보간 백분위 (numpy.percentile 기본과 같다)
        pos = (len(ns) - 1) * p
        lo, hi = math.floor(pos), math.ceil(pos)
        return (ns[lo] + (ns[hi] - ns[lo]) * (pos - lo)) / sr

    length = {
        "max_seconds": cfg["evaluation"]["meld_max_seconds"], "max_samples": max_n,
        "n_truncated": len(trunc),
        "n_truncated_by_class": {k: sum(1 for r in trunc if names_cls[r[6]] == k) for k in names_cls},
        "n_shorter_than_0_5s": len(short),
        "seconds_min": ns[0] / sr, "seconds_p50": q(0.5), "seconds_p90": q(0.9), "seconds_p99": q(0.99),
        "seconds_max": ns[-1] / sr,
        "note": "max_samples를 넘는 발화는 평가 때 앞에서부터 max_samples만 쓴다 (CREMA-D와 같은 규칙). 발화를 빼지 않는다",
    }
    meta = {
        "note": "scripts/build_meld_list.py가 만든 MELD test 평가 목록의 재현 정보. 시각과 경로는 넣지 않는다",
        "inputs_sha256": {
            LABEL_CSV: sha256_bytes(label_path.read_bytes()),
            SHA_LIST: sha256_bytes(Path(sha_list_path).read_bytes()),
            EXCLUSIONS: sha256_bytes(Path(exclusions_path).read_bytes()),
        },
        "rules": {
            "file": "dia{Dialogue_ID}_utt{Utterance_ID}.wav (데이터 루트 기준 " + AUDIO_DIR + ")",
            "label_map": dict(cfg["evaluation"]["meld_label_map"]),
            "excluded_labels": sorted(excluded_labels),
            "label_id": {k: i for i, k in enumerate(names_cls)},
            "exclusions": EXCLUSIONS + "의 파일(무음, 과도한 길이, 같은 오디오 묶음 전체)",
            "row_order": "Dialogue_ID, Utterance_ID 숫자 순",
            "unit_columns": "dialogue_id와 meld_speaker(라벨 파일의 Speaker)는 bootstrap 단위 후보로만 남긴다. 추론에 넣지 않는다",
            "columns": list(COLUMNS),
            "not_read": "MELD train과 dev, splits/counts.json",
        },
        "counts": {
            "label_rows": len(labels), "excluded_label_space": len(out_of_space),
            "excluded_defects_in_label_space": len(defects_in_space), "final": len(rows),
            "final_by_class": {k: cc[k] for k in names_cls},
        },
        "length": length,
    }
    return csv_bytes(COLUMNS, rows), meta


def outputs(cfg, list_bytes, meta):
    """{저장소 기준 상대 경로: 바이트}."""
    lp, mp = cfg["evaluation"]["meld_list"], cfg["evaluation"]["meld_meta"]
    meta = {**meta, "outputs_sha256": {Path(lp).name: sha256_bytes(list_bytes)}}
    return {lp: list_bytes, mp: json_bytes(meta)}


def main(argv=None, *, root=None, out_root=None, sha_list=None, exclusions=None):
    """종료 코드. root, out_root, sha_list, exclusions는 테스트 전용이다 (명령행에는 없다)."""
    ap = argparse.ArgumentParser(description="MELD test 평가 목록 생성과 검증")
    ap.add_argument("--write", action="store_true", help="두 파일이 모두 없을 때만 새로 만든다")
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    root = Path(root) if root is not None else data_root(cfg)
    base = Path(out_root) if out_root is not None else repo_path(".")
    try:
        list_bytes, meta = build(cfg, root, sha_list or repo_path(SHA_LIST), exclusions or repo_path(EXCLUSIONS))
    except BuildError as e:
        print(f"FAIL [생성] {e}\n생성 조건을 어겨 멈췄다. 아무것도 쓰지 않았다.", file=sys.stderr)
        return 1
    files = outputs(cfg, list_bytes, meta)
    ln = meta["length"]
    print(f"\n평가 목록 {meta['counts']['final']:,}개: " + ", ".join(f"{k} {v}" for k, v in meta["counts"]["final_by_class"].items()))
    print(f"길이(초): 최소 {ln['seconds_min']:.3f}, 중앙값 {ln['seconds_p50']:.3f}, p90 {ln['seconds_p90']:.3f}, "
          f"p99 {ln['seconds_p99']:.3f}, 최대 {ln['seconds_max']:.3f}")
    print(f"{ln['max_seconds']}초({ln['max_samples']:,} 샘플)를 넘어 잘리는 발화 {ln['n_truncated']}개: "
          + ", ".join(f"{k} {v}" for k, v in ln["n_truncated_by_class"].items()))
    print(f"0.5초 미만 발화 {ln['n_shorter_than_0_5s']}개 (보고용. 제외하지 않는다)")
    wrote = False
    if args.write:
        present = [k for k in files if (base / k).exists()]
        if present:
            same = all((base / k).is_file() and (base / k).read_bytes() == b for k, b in files.items())
            if not same:
                print(f"FAIL --write: 이미 파일이 있다 {present}. 덮어쓰지 않았다. 고정 목록을 다시 만들려면 사용자 승인이 "
                      "필요하다", file=sys.stderr)
                return 1
            print("이미 같은 내용의 파일이 있어 쓰지 않았다")
        else:
            for k, b in files.items():
                p = base / k
                p.parent.mkdir(parents=True, exist_ok=True)
                with open(p, "xb") as fp:
                    fp.write(b)
            wrote = True
    results = []
    for k, b in files.items():
        p = base / k
        ok = p.is_file() and p.read_bytes() == b
        print("PASS" if ok else "FAIL", "[검증]", k, "" if ok else ("(파일 없음)" if not p.is_file() else "(내용 다름)"))
        results.append(ok)
    print(f"{sum(results)}/{len(results)} 일치" + (" (새로 씀)" if wrote else ""))
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
