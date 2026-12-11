"""원본 데이터 검증 (docs/design.md 2절, 10절 단계 0).

원본 오디오에서 제외 규칙과 sha256을 다시 계산해 splits/의 고정 파일(v1에서 가져왔다)과 대조한다.
원본 데이터는 읽기만 한다.

CREMA-D 제외 목록(exclusions_cremad.csv)은 자동 규칙(무음, 과도한 길이, sha256이 같은 오디오)으로 잡은 파일에
청취로 확인한 같은 녹음(SAME_RECORDING)을 더한 것이다. 목록의 split 열은 v1의 옛 고정 분할 기준이고 그 분할 파일은
v2에 없다. 그래서 split 열은 train, val, test 가운데 하나인지만 보고 나머지 열(file, rule, sha256, duplicate_group)을
다시 계산한 값과 대조한다. 이 파일은 --write로도 다시 만들지 않는다 (split 열을 다시 만들 수 없다).

사용법
  python scripts/validate_data.py            검증만 한다. 하나라도 어긋나면 종료 코드 1.
  python scripts/validate_data.py --write    splits/의 sha256 목록과 MELD 제외 목록이 없을 때만 새로 만든다.
                                             내용이 다른 파일이 있으면 덮어쓰지 않고 실패한다.
"""
import argparse
import csv
import hashlib
import io
import json
import os
import sys
import wave
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("DATA_ROOT", REPO.parent / "data"))
SPLITS = REPO / "splits"
SPLIT_NAMES = ("train", "val", "test")  # exclusions_cremad.csv의 split 열 값 (v1의 옛 분할)

# 제외 규칙. 라벨이나 모델 결과와 무관한 속성만 쓴다.
SILENCE_DBFS = -60.0   # 파일 전체 RMS가 이 값 미만이면 무음
MAX_DUR_S = 45.0       # 이 길이를 넘으면 잘못 잘린 클립으로 본다

# CREMA-D 같은 녹음. 파일 바이트가 달라 sha256 규칙에는 걸리지 않지만 같은 녹음을 다르게 자르거나 다시 저장한 쌍이다.
# 2026-12-08 확인. scripts/find_outlier_candidates.py가 엔벨로프 상관 0.985 이상(파형 상관도 모두 0.98 이상)인 쌍으로
# 찾았고 청취로 같은 녹음임을 확인했다. 어느 파일명의 감정 코드와 메타데이터가 맞는지 알 수 없어 묶음 전체를 뺀다.
# v1에서 확정해 가져온 목록이다 (docs/design.md 2절).
SAME_RECORDING = (
    ("1072_IEO_ANG_LO", "1072_IEO_DIS_MD"),
    ("1017_IWL_ANG_XX", "1017_IWL_FEA_XX"),
    ("1020_IEO_ANG_LO", "1020_IEO_ANG_MD"),
    ("1067_IEO_DIS_LO", "1067_IEO_FEA_LO"),
    ("1028_IEO_HAP_LO", "1028_IEO_HAP_MD"),
)

# MELD 라벨을 6감정으로 옮긴다. surprise는 라벨 공간 밖이라 평가에서 뺀다.
MELD_MAP = {"anger": "anger", "disgust": "disgust", "fear": "fear", "joy": "happiness", "sadness": "sadness", "neutral": "neutral"}


def probe(path):
    """파일 하나의 (이름, sha256, 길이 초, RMS dBFS, 샘플레이트, 채널 수)."""
    b = Path(path).read_bytes()
    with wave.open(io.BytesIO(b)) as w:
        ch, sw, sr, n = w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes()
        raw = w.readframes(n)
    if sw != 2:
        raise ValueError(f"16bit PCM이 아님: {path}")
    usable = len(raw) // (2 * ch) * 2 * ch
    x = np.frombuffer(raw[:usable], dtype="<i2").reshape(-1, ch).astype(np.float64).mean(1) / 32768.0
    rms = float(20 * np.log10(max(np.sqrt((x ** 2).mean()), 1e-10))) if len(x) else -200.0
    return (Path(path).name, hashlib.sha256(b).hexdigest(), len(x) / sr, rms, sr, ch)


def scan(folder):
    files = sorted(str(p) for p in Path(folder).glob("*.wav"))
    return [probe(f) for f in files]  # 한 프로세스로 읽는다 (이 Mac은 CPU 하나만 쓴다)


def defects(rows):
    """{파일명: [규칙, sha256, 같은 오디오 묶음]}. 같은 오디오는 묶음 전체를 뺀다."""
    groups = defaultdict(list)
    for name, sha, *_ in rows:
        groups[sha].append(name)
    out = {}
    for name, sha, dur, rms, *_ in rows:
        rules = []
        if rms < SILENCE_DBFS:
            rules.append("silence")
        if dur > MAX_DUR_S:
            rules.append("too_long")
        if len(groups[sha]) > 1:
            rules.append("duplicate_audio")
        if rules:
            out[name] = ["+".join(rules), sha, "|".join(sorted(groups[sha])) if len(groups[sha]) > 1 else ""]
    return out


def same_recording(rows):
    """{파일명: [규칙, sha256, 같은 녹음 묶음]}. SAME_RECORDING 가운데 rows에 있는 파일만 담는다."""
    sha = {name: s for name, s, *_ in rows}
    out = {}
    for pair in SAME_RECORDING:
        names = sorted(f"{stem}.wav" for stem in pair)
        for name in names:
            if name in sha:
                out[name] = ["same_recording", sha[name], "|".join(names)]
    return out


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def same_text(path, text, write):
    """path의 내용이 text와 같은가. write면 파일이 없을 때만 쓴다 (내용이 다른 파일은 덮어쓰지 않는다)."""
    if write and not path.exists():
        path.write_text(text, encoding="utf-8")
        return True
    return path.exists() and path.read_text(encoding="utf-8") == text


def same_csv(path, header, rows, write):
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(header)
    w.writerows(rows)
    return same_text(path, buf.getvalue(), write)


def check_cremad_exclusions(path, excl):
    """exclusions_cremad.csv를 다시 계산한 제외 목록 {파일명: [규칙, sha256, 묶음]}과 대조한다. split 열은 v1의 옛 분할
    기준이라 train, val, test 가운데 하나인지만 본다. (같은가, 설명)."""
    if not path.exists():
        return False, "파일이 없다 (split 열을 다시 만들 수 없어 --write로도 만들지 않는다)"
    with open(path, encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))
    if not rows or rows[0] != ["file", "split", "rule", "sha256", "duplicate_group"]:
        return False, f"머리글이 다르다 {rows[:1]}"
    got = {r[0]: [r[2], r[3], r[4]] for r in rows[1:]}
    bad_split = [r[0] for r in rows[1:] if r[1] not in SPLIT_NAMES]
    order = [r[0] for r in rows[1:]] == sorted(excl)
    same = got == excl and len(got) == len(rows) - 1 and order and not bad_split
    return same, f"({len(excl)}개, split 열은 값의 종류만 확인)" + (f", split 값이 잘못된 행 {bad_split[:5]}" if bad_split else "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true", help="splits/의 sha256 목록과 MELD 제외 목록이 없을 때만 새로 만든다")
    args = ap.parse_args()
    results = []

    def check(name, cond, detail=""):
        results.append(bool(cond))
        print("PASS" if cond else "FAIL", name, detail)

    # 1. CREMA-D 오디오
    with open(DATA / "CREMA-D/meta/VideoDemographics.csv", encoding="utf-8") as f:
        speakers = {r["ActorID"] for r in csv.DictReader(f)}
    c = scan(DATA / "CREMA-D/AudioWAV")
    check("CREMA-D: 파일 7,442개, 모두 16 kHz mono", len(c) == 7442 and all(r[4] == 16000 and r[5] == 1 for r in c))
    check("CREMA-D: 화자 91명이 메타데이터와 같다", len(speakers) == 91 and {r[0][:4] for r in c} == speakers)
    check("CREMA-D: sha256 목록과 일치",
          same_text(SPLITS / "cremad_sha256.txt", "".join(f"{r[1]}  {r[0]}\n" for r in c), args.write))
    dc = defects(c)
    ds = same_recording(c)
    names_sr = [f"{stem}.wav" for pair in SAME_RECORDING for stem in pair]
    check("CREMA-D: 같은 녹음 목록의 파일이 모두 있고 중복 없음",
          len(names_sr) == len(set(names_sr)) == len(ds), f"({len(ds)}/{len(names_sr)}개)")
    check("CREMA-D: 같은 녹음이 자동 규칙으로 잡은 파일과 겹치지 않음", not set(ds) & set(dc),
          ", ".join(sorted(set(ds) & set(dc))))
    excl = {**ds, **dc}
    excl_by_rule = dict(sorted(Counter(v[0] for v in excl.values()).items()))
    ok, detail = check_cremad_exclusions(SPLITS / "exclusions_cremad.csv", excl)
    check("CREMA-D: 제외 목록과 일치", ok, detail + " " + ", ".join(f"{k} {v}" for k, v in excl_by_rule.items()))
    with open(DATA / "CREMA-D/meta/summaryTable.csv", encoding="utf-8") as f:
        vote = {r["FileName"]: r["VoiceVote"] for r in csv.DictReader(f)}
    check("CREMA-D: 모든 클립이 summaryTable에 있음", all(r[0][:-4] in vote for r in c))

    # 2. MELD test
    with open(DATA / "MELD/labels/test_sent_emo.csv", encoding="utf-8", errors="replace") as f:
        lab = {f"dia{r['Dialogue_ID']}_utt{r['Utterance_ID']}.wav": r["Emotion"] for r in csv.DictReader(f)}
    m = scan(DATA / "MELD/test_audio")
    check("MELD test: wav 2,610개가 라벨과 1:1 대응", len(m) == 2610 and {r[0] for r in m} == set(lab))
    check("MELD test: 모두 16 kHz mono", all(r[4] == 16000 and r[5] == 1 for r in m))
    check("MELD test: sha256 목록과 일치",
          same_text(SPLITS / "meld_test_sha256.txt", "".join(f"{r[1]}  {r[0]}\n" for r in m), args.write))
    dm = defects(m)
    check("MELD test: 제외 목록과 일치",
          same_csv(SPLITS / "exclusions_meld_test.csv", ["file", "emotion", "rule", "sha256", "duplicate_group"],
                   [[n, lab[n], *dm[n]] for n in sorted(dm)], args.write), f"({len(dm)}개)")
    final = [r for r in m if lab[r[0]] in MELD_MAP and r[0] not in dm]

    # 3. 개수 요약 (출력만. 파일로 쓰지 않는다)
    counts = {
        "cremad": {"wav": len(c), "speakers": len(speakers), "excluded": len(excl), "excluded_by_rule": excl_by_rule},
        "meld_test": {
            "wav": len(m),
            "surprise": sum(1 for r in m if lab[r[0]] == "surprise"),
            "defects": len(dm),
            "defects_not_surprise": sum(1 for n in dm if lab[n] in MELD_MAP),
            "final": len(final),
            "final_by_emotion": dict(sorted(Counter(MELD_MAP[lab[r[0]]] for r in final).items())),
        },
        "label_files_sha256": {
            p: file_sha(DATA / p) for p in
            ("CREMA-D/meta/summaryTable.csv", "CREMA-D/meta/VideoDemographics.csv", "MELD/labels/test_sent_emo.csv")
        },
    }
    print(json.dumps(counts, ensure_ascii=False))
    print(f"{sum(results)}/{len(results)} 통과" + (" (없는 목록 파일만 새로 씀)" if args.write else ""))
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
