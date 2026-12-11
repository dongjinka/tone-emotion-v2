"""CREMA-D manifest와 fold 파일 검증 (docs/design.md 2절, 10절 단계 0).

학습과 평가 코드가 읽는 유일한 CREMA-D 데이터 목록(manifest)과 5-fold 화자 목록을 원본에서 다시 계산해 v1에서 가져온
고정 파일과 바이트 단위로 대조한다. 규칙은 v1에서 확정한 그대로다 (design.md 2절의 sha256 표).

입력: 원본 메타데이터(CREMA-D/meta의 summaryTable.csv, finishedResponses.csv, finishedEmoResponses.csv), WAV 헤더,
splits/exclusions_cremad.csv, splits/cremad_sha256.txt. outputs/audit/의 탐색용 산출물은 읽지 않는다.
라벨 집계(공식 규칙), agreement, fold 규칙의 함수와 상수는 v1의 scripts/audit_voicevote.py에서 그대로 옮겨 왔다
(아래 "v1 감사 스크립트에서 옮긴 정의"). manifest_meta.json에 적힌 규칙 문장은 바이트 대조를 위해 v1 그대로 둔다.
원본 데이터와 splits/는 읽기만 한다. 오디오는 WAV 헤더만 읽는다. 단일 프로세스로 돈다.
파일명의 의도 감정 코드(intended_emotion_code)는 분석용 메타데이터이며 라벨이 아니다.

산출물 (기본 manifests/)
  crema_voice_perceived_manifest.csv  S0: VoiceVote가 단일 라벨이고 제외 목록에 없는 clip. clip_id 순
  folds/fold_{0..4}.json              fold별 train, val, test 화자 목록
  folds/fold_summary.csv              fold별 역할별 화자 수, clip 수, 클래스 분포
  manifest_meta.json                  입력과 산출물의 sha256, 생성 규칙, 패키지 버전, 개수 요약
실행마다 달라지는 값(시각, 커밋 해시, 경로)은 넣지 않는다. 같은 입력과 같은 패키지 버전이면 산출물은 바이트 단위로 같다.

사용법
  uv run python scripts/build_manifest.py
      검증만 한다. 원본에서 다시 계산한 내용이 산출물과 바이트 단위로 같은지 본다. 하나라도 다르면 종료 코드 1.
  uv run ... python scripts/build_manifest.py --write
      파일이 하나도 없을 때만 새로 만든다. 이미 있는 파일과 내용이 다르면 덮어쓰지 않고 실패한다.
  uv run ... python scripts/build_manifest.py --out DIR
      산출물 위치를 바꾼다 (시험용).
"""
import argparse
import csv
import hashlib
import io
import json
import os
import sys
import wave
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import StratifiedGroupKFold

# ---------- v1 감사 스크립트(scripts/audit_voicevote.py, v1 커밋 8e09ee3)에서 옮긴 정의. 값과 동작은 그대로다 ----------
REPO = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("DATA_ROOT", REPO.parent / "data"))
META = DATA / "CREMA-D/meta"
WAV_DIR = DATA / "CREMA-D/AudioWAV"
SPLITS = REPO / "splits"
CODES = "ADFHNS"  # 라벨 매핑. 순서가 class id다
CLASS_NAMES = ("anger", "disgust", "fear", "happiness", "neutral", "sadness")
LABEL_ID = {c: i for i, c in enumerate(CODES)}
VOICE_QUERY = "1"  # finishedResponses.queryType: 1 음성만, 2 얼굴만, 3 시청각
N_OUTER, OUTER_SEED, N_INNER = 5, 2026, 8  # 5-fold 화자 단위 CV. fold_id는 0부터 센다
# 공식 집계 규칙 (CREMA-D processFinishedResponses.R). finishedEmoResponses에서 ttr이 이 값(ms)을
# 엄격히 넘는 행의 (sessionNums, queryType, questNum)과 같은 키를 가진 finishedResponses 행을 뺀다.
OFFICIAL_TTR_MS = 10000


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_wavs():
    """WAV 헤더만 읽는다 (wave 모듈은 data chunk 앞에서 멈춘다)."""
    rows, bad = [], []
    for p in sorted(WAV_DIR.glob("*.wav")):
        try:
            with wave.open(str(p), "rb") as w:
                rows.append((p.stem, w.getframerate(), w.getnchannels(), w.getsampwidth(), w.getnframes()))
        except (wave.Error, EOFError) as e:
            bad.append((p.stem, str(e)))
    df = pd.DataFrame(rows, columns=["clip_id", "sr", "channels", "sampwidth", "nframes"])
    df["duration_sec"] = df.nframes / df.sr
    return df, bad


def tabulate(resp, clips):
    """clip별 감정 응답 수 [N, 6], 응답 수, 최다 득표 수, 최다 득표 집합(동률은 콜론, CODES 순)."""
    ct = pd.crosstab(resp.clipName, resp.respEmo).reindex(index=clips, columns=list(CODES), fill_value=0)
    a = ct.to_numpy()
    n, mx = a.sum(1), a.max(1)
    plur = [":".join(CODES[j] for j in range(6) if mx[i] > 0 and a[i, j] == mx[i]) for i in range(len(a))]
    return a, n, mx, plur


def resp_key(df):
    """공식 규칙의 응답 키 sessionNums*1000 + queryType*100 + questNum. 숫자가 아니면 NaN."""
    num = lambda c: pd.to_numeric(df[c], errors="coerce")  # noqa: E731
    return num("sessionNums") * 1000 + num("queryType") * 100 + num("questNum")


def official_keep(fe, fr):
    """공식 규칙으로 남길 finishedResponses 행 mask와 뺄 키 수. ttr이 숫자가 아닌 행은 건너뛴다."""
    slow = fe[pd.to_numeric(fe.ttr, errors="coerce") > OFFICIAL_TTR_MS]
    bad = set(resp_key(slow).dropna().astype(np.int64))
    k = resp_key(fr)
    assert not k.isna().any(), "finishedResponses에 숫자가 아닌 키 열"
    return ~k.astype(np.int64).isin(bad).to_numpy(), len(bad), int(pd.to_numeric(fe.ttr, errors="coerce").isna().sum())


def make_folds(d):
    """d는 clip_id 순으로 정렬된 부분집합. {화자: outer fold}, {화자: [fold별 역할]}."""
    spk = d.speaker_id.to_numpy()
    y = d.label_id.to_numpy().astype(int)
    speakers = sorted(set(spk))
    outer_of, roles = {}, {s: [""] * N_OUTER for s in speakers}
    outer = StratifiedGroupKFold(n_splits=N_OUTER, shuffle=True, random_state=OUTER_SEED)
    for f, (tr, te) in enumerate(outer.split(np.zeros(len(y)), y, spk)):
        inner = StratifiedGroupKFold(n_splits=N_INNER, shuffle=True, random_state=OUTER_SEED + f)
        itr, iva = next(inner.split(np.zeros(len(tr)), y[tr], spk[tr]))
        te_s, va_s, tr_s = set(spk[te]), set(spk[tr][iva]), set(spk[tr][itr])
        assert not (te_s & va_s) and not (te_s & tr_s) and not (va_s & tr_s), f"fold {f}: 화자 겹침"
        assert te_s | va_s | tr_s == set(speakers), f"fold {f}: 빠진 화자"
        for s in te_s:
            assert s not in outer_of, f"화자 {s}가 두 test fold에 있음"
            outer_of[s] = f
        for s in speakers:
            roles[s][f] = "test" if s in te_s else "val" if s in va_s else "train"
    assert set(outer_of) == set(speakers), "test fold에 한 번도 들어가지 않은 화자"
    return outer_of, roles


# ---------- 이 스크립트 ----------
OUT_DEFAULT = REPO / "manifests"

# 산출물 경로 (--out 기준 상대 경로)
MANIFEST = "crema_voice_perceived_manifest.csv"
FOLD_JSON = "folds/fold_{}.json"
FOLD_SUMMARY = "folds/fold_summary.csv"
META_JSON = "manifest_meta.json"

# manifest 열
COLUMNS = ("clip_id", "wav_path", "speaker_id", "voice_vote", "agreement", "label_id", "duration_sec",
           "sentence_code", "intended_emotion_code")
WAV_REL = "CREMA-D/AudioWAV/{}.wav"  # 데이터 루트 기준 상대 경로
ROUND_DIGITS = 6  # agreement, duration_sec 반올림 자릿수 (v1 감사 스크립트와 같다)
SR, CHANNELS, SAMPWIDTH = 16000, 1, 2  # 기대 형식: 16 kHz, mono, 16-bit PCM
ROLES = ("train", "val", "test")

# 기대값 (v1에서 확정, design.md 2절). 하나라도 다르면 쓰지 않고 멈춘다.
N_WAV = 7442
N_EXCLUDED = 17
N_EXCLUDED_BY_RULE = {"duplicate_audio": 6, "same_recording": 10, "silence": 1}
N_S0 = 6783
S0_CLASS_COUNTS = {"A": 983, "D": 544, "F": 644, "H": 351, "N": 3891, "S": 370}
N_SPEAKERS = 91

# 읽는 입력 파일. 키는 meta 파일에 적는 이름이다.
INPUTS = {
    "CREMA-D/meta/summaryTable.csv": META / "summaryTable.csv",
    "CREMA-D/meta/finishedResponses.csv": META / "finishedResponses.csv",
    "CREMA-D/meta/finishedEmoResponses.csv": META / "finishedEmoResponses.csv",
    "splits/exclusions_cremad.csv": SPLITS / "exclusions_cremad.csv",
    "splits/cremad_sha256.txt": SPLITS / "cremad_sha256.txt",
}


def ensure(name, cond, detail=""):
    """생성 조건. 어기면 아무것도 쓰지 않고 종료 코드 1로 멈춘다 (python -O에서도 꺼지지 않는다)."""
    if not cond:
        sys.exit(f"FAIL [생성] {name} {detail}\n생성 조건을 어겨 멈췄다. 산출물은 쓰지 않았다.")
    print("PASS [생성]", name, detail)


def csv_bytes(header, rows):
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(header)
    w.writerows(rows)
    return buf.getvalue().encode("utf-8")


def json_bytes(obj):
    return (json.dumps(obj, ensure_ascii=False, indent=1) + "\n").encode("utf-8")


def num(x):
    """float를 가장 짧은 왕복 표현으로 쓴다."""
    return repr(float(x))


def read_sha_list(path):
    """splits/cremad_sha256.txt -> [(파일명, sha256)]. 줄 형식은 'sha256  파일명.wav'."""
    pairs = []
    for line in path.read_text(encoding="utf-8").splitlines():
        h, name = line.split("  ", 1)
        pairs.append((name, h))
    return pairs


def build():
    """원본에서 산출물을 계산한다. ({상대 경로: bytes}, fold 요약 행)."""
    # 1. 입력
    wav, bad = load_wavs()
    W = wav.clip_id.tolist()
    ensure(f"WAV {N_WAV:,}개, 헤더 읽기 오류 없음, clip_id 중복 없음",
           not bad and len(W) == len(set(W)) == N_WAV, f"({len(W)}개, 오류 {len(bad)}개)")
    read = lambda k: pd.read_csv(INPUTS[k], dtype=str, keep_default_na=False)
    st = read("CREMA-D/meta/summaryTable.csv")
    fr = read("CREMA-D/meta/finishedResponses.csv")
    fe = read("CREMA-D/meta/finishedEmoResponses.csv")
    excl = read("splits/exclusions_cremad.csv")
    sha_pairs = read_sha_list(INPUTS["splits/cremad_sha256.txt"])

    # 2. 조인
    ensure("summaryTable의 FileName에 중복이 없고 WAV와 1:1 대응",
           st.FileName.is_unique and set(st.FileName) == set(W))
    ensure("sha256 목록이 WAV와 1:1 대응",
           sorted(n for n, _ in sha_pairs) == sorted(f"{c}.wav" for c in W) and all(len(h) == 64 for _, h in sha_pairs))
    sha = {n[:-4]: h for n, h in sha_pairs}
    vv = st.set_index("FileName").VoiceVote.reindex(W).tolist()
    vote_of = dict(zip(W, vv))
    ensure("VoiceVote 형식: ADFHNS 코드 하나, 또는 콜론으로 이은 동률",
           all(v and all(c in LABEL_ID for c in v.split(":")) for v in vv))

    # 3. 공식 규칙 투표 집계 (v1 감사 스크립트 3절과 같다).
    keep, _, _ = official_keep(fe, fr)
    voice = fr[keep & (fr.queryType == VOICE_QUERY).to_numpy()]
    A, n_resp, mx, plur = tabulate(voice, W)
    mism = [W[i] for i in range(len(W)) if plur[i] != vv[i]]
    ensure("공식 규칙 최다 득표 집합 = VoiceVote (전체 clip)", not mism, f"(불일치 {len(mism)}개)")
    # agreement와 duration_sec (v1 감사 스크립트 3절과 5절과 같은 정의).
    agree = np.round(mx / np.maximum(n_resp, 1), ROUND_DIGITS)
    dur = np.round(wav.duration_sec.to_numpy(), ROUND_DIGITS)

    # 4. 제외 목록
    files = excl.file.tolist()
    E = {f[:-4] for f in files if f.endswith(".wav")}
    ensure(f"제외 목록 {N_EXCLUDED}개, 파일명 중복 없음, 모두 WAV에 있음",
           len(files) == len(E) == N_EXCLUDED and E <= set(W), f"({len(files)}개)")
    by_rule = dict(sorted(Counter(excl.rule).items()))
    ensure("제외 목록 규칙별 개수", by_rule == N_EXCLUDED_BY_RULE, str(by_rule))

    # 5. manifest (S0)
    pos = [i for i in range(len(W)) if vv[i] in LABEL_ID and W[i] not in E]
    rows = []
    for i in pos:
        c = W[i]
        parts = c.split("_")
        rows.append([c, WAV_REL.format(c), parts[0], vv[i], num(agree[i]), LABEL_ID[vv[i]], num(dur[i]),
                     parts[1], parts[2]])
    ids = [r[0] for r in rows]
    ensure("clip_id 중복 없음, clip_id 순 정렬", len(ids) == len(set(ids)) and ids == sorted(ids))
    ensure("clip_id 형식: 화자 4자리_문장_의도 감정_강도",
           all(len(r[0].split("_")) == 4 and len(r[2]) == 4 and r[2].isdigit() for r in rows))
    ensure("제외 목록 clip이 manifest에 없음", not set(ids) & E)
    ensure("동률 라벨 clip이 manifest에 없음", not any(":" in r[3] for r in rows))
    ensure("label_id가 0~5이고 voice_vote와 대응",
           all(0 <= r[5] < len(CODES) and CODES[r[5]] == r[3] for r in rows))
    ensure("voice_vote 클래스의 득표 수가 최다 득표 수와 같고 응답 수가 0보다 큼",
           all(A[i, LABEL_ID[vv[i]]] == mx[i] and n_resp[i] > 0 for i in pos))
    hdr = wav.iloc[pos]
    ensure("WAV가 모두 16 kHz mono 16-bit이고 0 frame이 아님",
           bool(((hdr.sr == SR) & (hdr.channels == CHANNELS) & (hdr.sampwidth == SAMPWIDTH) & (hdr.nframes > 0)).all()))
    missing = [r[1] for r in rows if not (DATA / r[1]).is_file()]
    ensure("wav_path 파일이 모두 있음", not missing, f"(없음 {len(missing)}개)")
    sha_m = [sha[c] for c in ids]
    ensure("manifest 안에 sha256 중복 없음", len(set(sha_m)) == len(sha_m))
    cc = Counter(r[3] for r in rows)
    speakers = sorted({r[2] for r in rows})
    ensure(f"S0 {N_S0:,}개", len(rows) == N_S0, f"({len(rows)}개)")
    ensure("클래스별 개수", {k: cc[k] for k in CODES} == S0_CLASS_COUNTS,
           "(" + ", ".join(f"{k} {cc[k]}" for k in CODES) + ")")
    ensure(f"화자 {N_SPEAKERS}명", len(speakers) == N_SPEAKERS, f"({len(speakers)}명)")

    # 6. fold. 입력은 manifest 행 순서(clip_id 순), y=label_id, groups=speaker_id.
    d = pd.DataFrame({"speaker_id": [r[2] for r in rows], "label_id": [r[5] for r in rows]})
    _, roles = make_folds(d)
    folds = [{r: sorted(s for s in speakers if roles[s][f] == r) for r in ROLES} for f in range(N_OUTER)]
    for f, fd in enumerate(folds):
        tr, va, te = (set(fd[r]) for r in ROLES)
        ensure(f"fold {f}: train, val, test 화자가 서로 겹치지 않고 합치면 {N_SPEAKERS}명",
               tr and va and te and not (tr & va or tr & te or va & te) and tr | va | te == set(speakers),
               f"(train {len(tr)}, val {len(va)}, test {len(te)})")
    n_test = Counter(s for fd in folds for s in fd["test"])
    ensure("각 화자가 test에 정확히 한 번", set(n_test) == set(speakers) and set(n_test.values()) == {1})
    summary = []
    for f, fd in enumerate(folds):
        for r in ROLES:
            y = d.label_id[d.speaker_id.isin(fd[r])].to_numpy()
            summary.append([f, r, len(fd[r]), len(y), *np.bincount(y, minlength=len(CODES)).tolist()])
    ensure("모든 fold의 train, val, test에 6개 클래스가 모두 있음", all(min(s[4:]) > 0 for s in summary),
           f"(역할별 최소 클래스 수 train {min(min(s[4:]) for s in summary if s[1] == 'train')}, "
           f"val {min(min(s[4:]) for s in summary if s[1] == 'val')}, "
           f"test {min(min(s[4:]) for s in summary if s[1] == 'test')})")
    ensure("fold별 clip 수 합 = manifest", all(sum(s[3] for s in summary if s[0] == f) == len(rows)
                                             for f in range(N_OUTER)))

    # 7. 산출물
    out = {MANIFEST: csv_bytes(COLUMNS, rows)}
    for f, fd in enumerate(folds):
        out[FOLD_JSON.format(f)] = json_bytes({"fold_id": f, **fd})
    out[FOLD_SUMMARY] = csv_bytes(["fold_id", "role", "n_speakers", "n_clips", *CLASS_NAMES], summary)
    headers = csv_bytes(["clip_id", "sr", "channels", "sampwidth", "nframes"],
                        wav[["clip_id", "sr", "channels", "sampwidth", "nframes"]].values.tolist())
    single = sum(v in LABEL_ID for v in vv)
    meta = {
        "note": "scripts/build_manifest.py가 만든 고정 산출물의 재현 정보. 실행마다 달라지는 값(시각, 커밋 해시, 경로)은 넣지 않는다",
        "inputs_sha256": {k: sha256(p) for k, p in INPUTS.items()},
        "wav_headers_sha256": hashlib.sha256(headers).hexdigest(),
        "wav_headers_note": "WAV 7,442개의 clip_id, sr, channels, sampwidth, nframes를 clip_id 순 CSV로 쓴 바이트의 sha256",
        "outputs_sha256": {k: hashlib.sha256(b).hexdigest() for k, b in out.items()},
        "rules": {
            "sample": "S0: summaryTable.csv의 VoiceVote가 코드 하나(A, D, F, H, N, S)이고 splits/exclusions_cremad.csv에 "
                      "없는 clip. 콜론으로 이은 동률은 제외",
            "label_id": dict(LABEL_ID),
            "class_names": list(CLASS_NAMES),
            "agreement": (f"finishedEmoResponses.csv에서 ttr > {OFFICIAL_TTR_MS} ms인 응답 키(sessionNums*1000+"
                          f"queryType*100+questNum)를 finishedResponses.csv에서 뺀 뒤(CREMA-D 공식 규칙), queryType "
                          f"{VOICE_QUERY} 응답의 최다 득표 수 / 응답 수. 소수 {ROUND_DIGITS}자리 반올림"),
            "duration_sec": f"WAV 헤더의 nframes / sample rate. 소수 {ROUND_DIGITS}자리 반올림",
            "wav_path": "데이터 루트(DATA_ROOT, 기본 ../data) 기준 상대 경로",
            "speaker_id": "clip_id의 앞 4자리",
            "intended_emotion_code": "파일명의 의도 감정 코드. 분석용 메타데이터이며 라벨이 아니다",
            "row_order": "clip_id 순",
            "fold_input": "manifest 행 순서(clip_id 순), y=label_id, groups=speaker_id",
            "outer": {"method": "sklearn.model_selection.StratifiedGroupKFold", "n_splits": N_OUTER,
                      "shuffle": True, "random_state": OUTER_SEED},
            "inner": {"method": "sklearn.model_selection.StratifiedGroupKFold", "n_splits": N_INNER,
                      "shuffle": True, "random_state": f"{OUTER_SEED} + fold_id",
                      "random_state_by_fold": [OUTER_SEED + f for f in range(N_OUTER)],
                      "input": "outer train", "val": "첫 split의 test 쪽 화자, 나머지는 train"},
            "fold_id": "0부터",
        },
        "packages": {"numpy": np.__version__, "pandas": pd.__version__, "scikit-learn": sklearn.__version__},
        "counts": {
            "wav": len(W), "single_label": single, "tie": len(W) - single,
            "excluded": len(E), "excluded_by_rule": by_rule,
            "excluded_single_label": sum(vote_of[c] in LABEL_ID for c in E),
            "manifest_clips": len(rows), "class_counts": {CLASS_NAMES[LABEL_ID[k]]: cc[k] for k in CODES},
            "speakers": len(speakers),
            "test_speakers_by_fold": [len(fd["test"]) for fd in folds],
        },
    }
    out[META_JSON] = json_bytes(meta)
    return out, summary


def json_diff(a, b):
    """두 JSON 바이트의 최상위 키 가운데 값이 다른 것. 해석할 수 없으면 None."""
    try:
        x, y = json.loads(a), json.loads(b)
    except ValueError:
        return None
    return sorted(k for k in set(x) | set(y) if x.get(k) != y.get(k))


def main():
    ap = argparse.ArgumentParser(description="CREMA-D manifest와 fold 파일 생성, 검증")
    ap.add_argument("--write", action="store_true", help="파일이 하나도 없을 때만 새로 만든다")
    ap.add_argument("--out", type=Path, default=OUT_DEFAULT, help="산출물 위치 (시험용)")
    args = ap.parse_args()
    out_dir = args.out
    files, summary = build()

    wrote = False
    if args.write:
        present = [k for k in files if (out_dir / k).exists()]
        if not present:
            for k, b in files.items():
                (out_dir / k).parent.mkdir(parents=True, exist_ok=True)
                (out_dir / k).write_bytes(b)
            wrote = True
            print(f"새로 씀: {out_dir} ({len(files)}개 파일)")
        elif len(present) == len(files) and all((out_dir / k).read_bytes() == b for k, b in files.items()):
            print(f"이미 같은 내용의 파일이 있어 쓰지 않았다: {out_dir}")
        else:
            differ = [k for k in present if (out_dir / k).read_bytes() != files[k]]
            absent = [k for k in files if k not in present]
            sys.exit(f"FAIL --write: {out_dir}에 이미 산출물이 있다 (내용이 다른 파일 {differ or '없음'}, "
                     f"없는 파일 {absent or '없음'}). 덮어쓰지 않았다. manifest와 fold 파일은 고정 파일이므로 "
                     "다시 만들려면 사용자 승인이 필요하다.")

    results = []
    for k, b in files.items():
        p = out_dir / k
        ok = p.is_file() and p.read_bytes() == b
        detail = ""
        if not p.is_file():
            detail = "(파일 없음)"
        elif not ok:
            keys = json_diff(p.read_bytes(), b) if k.endswith(".json") else None
            detail = "(내용 다름" + (f": 값이 다른 키 {keys}" if keys else "") + ")"
        print("PASS" if ok else "FAIL", "[검증]", out_dir / k, detail)
        results.append(ok)

    print("\nfold 요약 (fold, role, 화자, clip, " + ", ".join(CLASS_NAMES) + ")")
    for s in summary:
        print(" ", *s)
    print(f"{sum(results)}/{len(results)} 일치" + (" (새로 씀)" if wrote else ""))
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
