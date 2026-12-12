"""RAVDESS zero-shot 평가 목록 생성과 검증 (docs/design.md 13.2절 E2). 학습 없음, RAVDESS로는 아무것도 고르지 않는다.

기준: docs/design.md 13.2절 (데이터, 전처리, 지표), 8절 (MELD 보조 평가와 같은 방식), 9절 (누수 방지).
v2 본 실행의 best 체크포인트를 fine-tuning 없이 RAVDESS 음성 단독 발화에 적용할 평가 목록을 만든다.

입력 (읽기만)
  데이터 루트(DATA_ROOT, 기본 ../data)의 RAVDESS/Actor_01 ~ Actor_24/*.wav (1,440개 전부 읽어 sha256과 형식을 본다)
규칙
  1. 파일 이름은 MM-VV-EE-II-SS-RR-AA.wav다 (modality, vocal channel, emotion, intensity, statement, repetition, actor).
     modality 03(오디오 단독), vocal channel 01(speech)만 있어야 한다. actor 칸은 폴더 번호와 같아야 한다.
     emotion 01 neutral, 02 calm, 03 happy, 04 sad, 05 angry, 06 fearful, 07 disgust, 08 surprised.
     intensity 01 normal, 02 strong (neutral은 01만 있다). statement 01, 02. repetition 01, 02.
     배우마다 이 조합 60개가 정확히 한 번씩 있어야 한다 (24명 x 60 = 1,440).
  2. 정답은 의도 감정이다. 6감정 대응은 LABEL_MAP이고 label_id는 설정의 labels.class_names 순서다 (CREMA-D와 같다).
     calm과 surprised는 라벨 공간 밖이라 뺀다. 그 밖의 감정 코드가 나오면 멈춘다.
  3. 형식: 48 kHz, 16-bit PCM, 1채널 또는 2채널. 2채널 파일은 두 채널이 샘플 단위로 같아야 한다 (캐시는 첫 채널을 쓴다.
     두 채널이 같으므로 평균과 같다). 다르면 멈춘다.
  4. strong_subset 열: intensity 02이거나 neutral인 clip은 1 (design.md 13.2절의 보조 부분집합).
  5. 순서는 actor, clip_id 순이다.
  6. 길이: 캐시는 16 kHz로 바꾼 뒤 앞에서부터 audio.max_samples(4.5초)만 쓴다. 16 kHz 길이는 ceil(n x 16000 / 48000)이고
     잘리는 clip 수를 meta와 화면에 보고한다. clip을 빼지 않는다.
기대값 (RAVDESS 구성, design.md 13.2절): 파일 1,440개, 라벨 공간 밖 384개, 평가 목록 1,056개 (anger, disgust, fear,
  happiness, sadness 각 192, neutral 96), strong 부분집합 576개. 다르면 아무것도 쓰지 않고 멈춘다.

산출물 (저장소 기준 LIST_PATH, META_PATH)
  manifests/ravdess_eval_list.csv   COLUMNS. wav_sha256은 48 kHz 원본 파일의 sha256 (캐시 생성 때 대조한다)
  manifests/ravdess_eval_meta.json  입력 sha256(1,440개 파일 전체 목록의 sha256), 규칙, 개수, 길이 요약, 산출물 sha256.
                                    시각과 경로는 넣지 않는다
같은 입력이면 바이트 단위로 같다. 이 목록은 한 번 만들어 고정한다 (다시 만들 이유가 생기면 사용자에게 묻는다).
설정(configs/)을 바꾸지 않으려고 RAVDESS 값(라벨 대응, 경로, 캐시 위치)은 이 파일에 둔다. scripts/build_ravdess_cache.py와
scripts/eval_ravdess.py가 이 모듈을 import해 같은 값을 쓴다.

사용법 (저장소 루트에서)
  python scripts/build_ravdess_list.py            검증만 한다 (기본). 다시 계산한 내용과 파일이 바이트 단위로 같은지 본다.
                                                  파일이 없거나 다르면 종료 코드 1 (개수와 분포는 그래도 출력한다)
  python scripts/build_ravdess_list.py --write    두 파일이 모두 없을 때만 새로 만든다. 하나라도 있으면 덮어쓰지 않는다
"""
import argparse
import ast
import csv
import hashlib
import io
import json
import math
import os
import re
import sys
import wave
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src.config import DEFAULT_CONFIG, data_root, load_config, repo_path, sha256_file  # noqa: E402

AUDIO_ROOT = "RAVDESS"                       # 데이터 루트 기준
LIST_PATH = "manifests/ravdess_eval_list.csv"  # 저장소 기준
META_PATH = "manifests/ravdess_eval_meta.json"
LIST_KIND = "ravdess_eval_list"
CACHE_DIR = "outputs/cache/ravdess_logmel"   # 저장소 기준 (outputs/cache/는 .gitignore 안)
CACHE_DIR_ENV = "RAVDESS_LOGMEL_CACHE_DIR"
SOURCE_RATE = 48000
SOURCE_WIDTH = 2                             # 16-bit PCM
SOURCE_CHANNELS = (1, 2)
ROUND_DIGITS = 6

FILE_RE = re.compile(r"(\d\d)-(\d\d)-(\d\d)-(\d\d)-(\d\d)-(\d\d)-(\d\d)\.wav")
ACTOR_DIR_RE = re.compile(r"Actor_(\d\d)")
MODALITY, VOCAL = "03", "01"                 # 오디오 단독, speech
EMOTIONS = {"01": "neutral", "02": "calm", "03": "happy", "04": "sad", "05": "angry", "06": "fearful", "07": "disgust",
            "08": "surprised"}
LABEL_MAP = {"angry": "anger", "disgust": "disgust", "fearful": "fear", "happy": "happiness", "neutral": "neutral",
             "sad": "sadness"}
EXCLUDED_EMOTIONS = ("calm", "surprised")
STRONG_INTENSITY = "02"
COLUMNS = ("clip_id", "wav_path", "actor", "emotion_code", "ravdess_emotion", "label_id", "intensity", "statement",
           "repetition", "strong_subset", "channels", "n_samples", "duration_sec", "wav_sha256")

# 기대값 (design.md 13.2절)
N_ACTORS = 24
N_FILES = 1440
N_EXCLUDED_LABEL = 384
N_FINAL = 1056
N_STRONG = 576
FINAL_CLASS_COUNTS = {"anger": 192, "disgust": 192, "fear": 192, "happiness": 192, "neutral": 96, "sadness": 192}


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


# ---------- 정의 ----------
def expected_combos():
    """배우 한 명의 (emotion, intensity, statement, repetition) 60개. neutral은 intensity 01만."""
    out = set()
    for e in EMOTIONS:
        for i in (("01",) if EMOTIONS[e] == "neutral" else ("01", "02")):
            for s in ("01", "02"):
                for r in ("01", "02"):
                    out.add((e, i, s, r))
    return out


def parse_name(name):
    """파일 이름 -> {modality, vocal, emotion_code, intensity, statement, repetition, actor}. 형식이 다르면 BuildError."""
    m = FILE_RE.fullmatch(name)
    if not m:
        raise BuildError(f"{name}: 파일 이름이 MM-VV-EE-II-SS-RR-AA.wav 형식이 아니다")
    mo, vo, e, i, s, r, a = m.groups()
    if (mo, vo) != (MODALITY, VOCAL):
        raise BuildError(f"{name}: modality {mo}, vocal channel {vo} (03, 01이어야 한다)")
    if e not in EMOTIONS or i not in ("01", "02") or s not in ("01", "02") or r not in ("01", "02"):
        raise BuildError(f"{name}: 감정, 강도, 문장, 반복 코드가 정의 밖이다")
    if EMOTIONS[e] == "neutral" and i != "01":
        raise BuildError(f"{name}: neutral은 intensity 01만 있다")
    if not 1 <= int(a) <= 99:
        raise BuildError(f"{name}: actor 번호 {a}")
    return {"modality": mo, "vocal": vo, "emotion_code": e, "intensity": i, "statement": s, "repetition": r, "actor": a}


def is_strong(emotion, intensity):
    """design.md 13.2절 보조 부분집합: 강한 강도(intensity 02) clip과 neutral 전부."""
    return intensity == STRONG_INTENSITY or emotion == "neutral"


def check_label_map(cfg):
    """LABEL_MAP이 labels.class_names와 1:1이고 제외 감정과 겹치지 않는지. {RAVDESS 감정: label_id}."""
    names = list(cfg["labels"]["class_names"])
    if sorted(LABEL_MAP.values()) != sorted(names) or len(set(LABEL_MAP.values())) != len(LABEL_MAP):
        raise BuildError(f"LABEL_MAP {LABEL_MAP}이 labels.class_names {names}와 1:1이 아니다")
    if set(LABEL_MAP) & set(EXCLUDED_EMOTIONS) or set(LABEL_MAP) | set(EXCLUDED_EMOTIONS) != set(EMOTIONS.values()):
        raise BuildError("LABEL_MAP과 제외 감정이 RAVDESS 감정 8개를 겹침 없이 나누지 않는다")
    return {k: names.index(v) for k, v in LABEL_MAP.items()}


def target_length(n_source, cfg):
    """48 kHz 원본 n개를 audio.sample_rate로 바꾼 길이 = ceil(n x sr / 48000) (scipy.signal.resample_poly 출력 길이)."""
    g = math.gcd(cfg["audio"]["sample_rate"], SOURCE_RATE)
    up, down = cfg["audio"]["sample_rate"] // g, SOURCE_RATE // g
    return -(-n_source * up // down)


def read_source(b, name):
    """WAV 바이트 -> (형식 (rate, channels, width), int16 [n, channels]). 형식이나 길이가 틀리면 BuildError."""
    with wave.open(io.BytesIO(b)) as w:
        fmt = (w.getframerate(), w.getnchannels(), w.getsampwidth())
        comp, n = w.getcomptype(), w.getnframes()
        raw = w.readframes(n)
    if fmt[0] != SOURCE_RATE or fmt[2] != SOURCE_WIDTH or fmt[1] not in SOURCE_CHANNELS or comp != "NONE":
        raise BuildError(f"{name}: 형식 (sr, 채널, sample width, 압축) {fmt + (comp,)}가 "
                         f"({SOURCE_RATE}, {SOURCE_CHANNELS}, {SOURCE_WIDTH}, NONE)이 아니다")
    if n <= 0 or len(raw) != n * fmt[1] * fmt[2]:
        raise BuildError(f"{name}: 프레임 수 {n}와 data 길이 {len(raw)} 바이트가 맞지 않는다")
    return fmt, np.frombuffer(raw, dtype="<i2").reshape(n, fmt[1])


def mono_int16(x, name):
    """int16 [n, channels] -> int16 [n]. 2채널이면 두 채널이 같아야 한다 (첫 채널 = 평균)."""
    if x.shape[1] == 1:
        return x[:, 0]
    if not np.array_equal(x[:, 0], x[:, 1]):
        raise BuildError(f"{name}: 2채널인데 두 채널이 다르다 (내림 규칙이 정해지지 않았다)")
    return x[:, 0]


# ---------- 코드 지문 (scripts/build_ravdess_cache.py와 scripts/eval_ravdess.py가 쓴다) ----------
def source_digests(text, names):
    """파이썬 소스 text에서 최상위 함수와 클래스 names의 소스 sha256. names가 None이면 파일 전체 ({"*": sha256}).
    없는 이름은 None."""
    if names is None:
        return {"*": sha256_bytes(text.encode("utf-8"))}
    tree = ast.parse(text)
    seg = {n.name: ast.get_source_segment(text, n) for n in tree.body
           if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))}
    return {k: (sha256_bytes(seg[k].encode("utf-8")) if seg.get(k) is not None else None) for k in names}


def code_digests(spec, read):
    """spec: {저장소 기준 경로: 이름 목록 또는 None}, read(경로) -> 소스 문자열 또는 None. {경로: {이름: sha256}} 또는
    읽지 못한 경로는 None."""
    out = {}
    for path, names in spec.items():
        text = read(path)
        out[path] = None if text is None else source_digests(text, names)
    return out


def worktree_source(path):
    p = REPO / path
    return p.read_text(encoding="utf-8") if p.is_file() else None


# ---------- 목록 생성 ----------
def build(cfg, root):
    """(목록 csv 바이트, meta dict(산출물 sha256 제외)). 조건을 어기면 BuildError."""
    label_of = check_label_map(cfg)
    names_cls = list(cfg["labels"]["class_names"])
    sr, max_n = cfg["audio"]["sample_rate"], cfg["audio"]["max_samples"]
    min_n = cfg["features"]["n_fft"] // 2 + 1  # LogMel이 받는 가장 짧은 파형 (reflect 패딩)
    base = Path(root) / AUDIO_ROOT
    entries = sorted(p.name for p in base.iterdir() if not p.name.startswith(".")) if base.is_dir() else []
    actors = [e for e in entries if ACTOR_DIR_RE.fullmatch(e) and (base / e).is_dir()]
    ensure(f"{AUDIO_ROOT}/ 아래가 Actor_XX 폴더 {N_ACTORS}개뿐", len(actors) == N_ACTORS and actors == entries,
           f"(폴더 {len(actors)}개, 다른 항목 {sorted(set(entries) - set(actors))[:5]})")
    combos = expected_combos()
    files, sha_lines, by_code, stereo = [], [], Counter(), []
    for d in actors:
        a = ACTOR_DIR_RE.fullmatch(d).group(1)
        names = sorted(p.name for p in (base / d).iterdir() if not p.name.startswith("."))
        seen = set()
        for name in names:
            f = parse_name(name)
            if f["actor"] != a:
                raise BuildError(f"{d}/{name}: 파일 이름의 actor {f['actor']}가 폴더 번호 {a}와 다르다")
            key = (f["emotion_code"], f["intensity"], f["statement"], f["repetition"])
            if key in seen:
                raise BuildError(f"{d}/{name}: 같은 조합이 두 번 있다")
            seen.add(key)
            rel = f"{AUDIO_ROOT}/{d}/{name}"
            b = (base / d / name).read_bytes()
            digest = sha256_bytes(b)
            fmt, x = read_source(b, rel)
            mono_int16(x, rel)
            if fmt[1] == 2:
                stereo.append(name[:-4])
            sha_lines.append(f"{digest}  {rel}\n")
            by_code[f["emotion_code"]] += 1
            files.append({**f, "clip_id": name[:-4], "wav_path": rel, "channels": fmt[1], "n_samples": x.shape[0],
                          "wav_sha256": digest})
        if seen != combos:
            raise BuildError(f"{d}: 조합 {len(seen)}개가 기대한 60개와 다르다 (빠진 것 {sorted(combos - seen)[:3]})")
    ensure(f"파일 {N_FILES:,}개, 배우마다 조합 60개", len(files) == N_FILES, f"({len(files)}개)")
    kept = [f for f in files if EMOTIONS[f["emotion_code"]] in LABEL_MAP]
    out_of_space = [f for f in files if EMOTIONS[f["emotion_code"]] in EXCLUDED_EMOTIONS]
    ensure(f"라벨 공간 밖({', '.join(EXCLUDED_EMOTIONS)}) {N_EXCLUDED_LABEL}개", len(out_of_space) == N_EXCLUDED_LABEL,
           f"({len(out_of_space)}개)")
    ensure("남은 파일이 모두 6감정 가운데 하나", len(kept) + len(out_of_space) == len(files))
    kept.sort(key=lambda f: (f["actor"], f["clip_id"]))
    rows = []
    for f in kept:
        emo = EMOTIONS[f["emotion_code"]]
        rows.append([f["clip_id"], f["wav_path"], f["actor"], f["emotion_code"], emo, label_of[emo], f["intensity"],
                     f["statement"], f["repetition"], int(is_strong(emo, f["intensity"])), f["channels"],
                     f["n_samples"], repr(round(f["n_samples"] / SOURCE_RATE, ROUND_DIGITS)), f["wav_sha256"]])
    ensure(f"평가 목록 {N_FINAL:,}개", len(rows) == N_FINAL, f"({len(rows)}개)")
    cc = Counter(names_cls[r[5]] for r in rows)
    ensure("클래스별 개수", {k: cc[k] for k in names_cls} == FINAL_CLASS_COUNTS,
           "(" + ", ".join(f"{k} {cc[k]}" for k in names_cls) + ")")
    strong = [r for r in rows if r[9] == 1]
    sc = Counter(names_cls[r[5]] for r in strong)
    ensure(f"strong 부분집합 {N_STRONG}개 (intensity 02와 neutral)", len(strong) == N_STRONG, f"({len(strong)}개)")
    actors_kept = sorted({r[2] for r in rows})
    ensure("모든 배우가 평가 목록과 strong 부분집합에 있다",
           len(actors_kept) == N_ACTORS and sorted({r[2] for r in strong}) == actors_kept)
    n16 = {r[0]: target_length(r[11], cfg) for r in rows}
    too_short = [c for c, n in n16.items() if n < min_n]
    ensure(f"16 kHz로 바꾼 길이가 모두 {min_n} 샘플 이상 (log-mel의 reflect 패딩)", not too_short,
           f"짧은 clip {too_short[:5]}" if too_short else "")
    secs = sorted(r[11] / SOURCE_RATE for r in rows)
    trunc = [r for r in rows if n16[r[0]] > max_n]

    def q(p):  # 선형 보간 백분위 (numpy.percentile 기본과 같다)
        pos = (len(secs) - 1) * p
        lo, hi = math.floor(pos), math.ceil(pos)
        return secs[lo] + (secs[hi] - secs[lo]) * (pos - lo)

    length = {
        "max_seconds": cfg["audio"]["max_seconds"], "max_samples_16k": max_n,
        "n_truncated": len(trunc),
        "n_truncated_by_class": {k: sum(1 for r in trunc if names_cls[r[5]] == k) for k in names_cls},
        "n_truncated_strong": sum(1 for r in trunc if r[9] == 1),
        "seconds_min": secs[0], "seconds_p50": q(0.5), "seconds_p90": q(0.9), "seconds_max": secs[-1],
        "note": "16 kHz로 바꾼 길이가 max_samples를 넘는 clip은 캐시에서 앞에서부터 max_samples만 쓴다 (CREMA-D, MELD와 "
                "같은 규칙). clip을 빼지 않는다",
    }
    meta = {
        "note": "scripts/build_ravdess_list.py가 만든 RAVDESS zero-shot 평가 목록의 재현 정보 (docs/design.md 13.2절). "
                "시각과 경로는 넣지 않는다",
        "inputs_sha256": {
            f"{AUDIO_ROOT} 전체 WAV 목록": sha256_bytes("".join(sha_lines).encode("utf-8")),
            "rule": "줄 'sha256  RAVDESS/Actor_XX/파일명.wav'(경로 순, 끝 줄바꿈)을 이어 붙인 UTF-8 바이트의 sha256. "
                    "평가 목록 clip은 목록의 wav_sha256 열로도 남긴다",
        },
        "rules": {
            "file": "MM-VV-EE-II-SS-RR-AA.wav (modality 03, vocal channel 01, emotion, intensity, statement, repetition, "
                    "actor)",
            "emotion_codes": dict(EMOTIONS),
            "label_map": dict(LABEL_MAP),
            "excluded_emotions": list(EXCLUDED_EMOTIONS),
            "label_id": {k: i for i, k in enumerate(names_cls)},
            "label_source": "의도 감정(파일 이름의 emotion 코드)",
            "strong_subset": "intensity 02이거나 neutral (neutral은 intensity 01만 있다)",
            "format": f"{SOURCE_RATE} Hz, 16-bit PCM, 1채널 또는 두 채널이 같은 2채널",
            "row_order": "actor, clip_id 순",
            "columns": list(COLUMNS),
        },
        "counts": {
            "files": len(files), "files_by_emotion_code": {k: by_code[k] for k in sorted(by_code)},
            "excluded_label_space": len(out_of_space), "final": len(rows),
            "final_by_class": {k: cc[k] for k in names_cls},
            "strong": len(strong), "strong_by_class": {k: sc[k] for k in names_cls},
            "actors": len(actors_kept),
            "stereo_files": sorted(stereo), "stereo_in_final": sorted(set(stereo) & {r[0] for r in rows}),
        },
        "length": length,
    }
    return csv_bytes(COLUMNS, rows), meta


def outputs(list_bytes, meta):
    """{저장소 기준 상대 경로: 바이트}."""
    meta = {**meta, "outputs_sha256": {Path(LIST_PATH).name: sha256_bytes(list_bytes)}}
    return {LIST_PATH: list_bytes, META_PATH: json_bytes(meta)}


# ---------- 목록 읽기 (캐시와 평가) ----------
@dataclass(frozen=True)
class RavdessList:
    """src.meld.MeldLogMelDataset이 읽는 이름(sha256, clip_ids, label)을 그대로 쓴다."""
    path: Path
    sha256: str
    clip_ids: tuple
    wav_path: tuple
    label: tuple
    actor: tuple
    intensity: tuple
    strong: tuple
    n_samples: tuple
    wav_sha256: tuple
    meta: dict

    def __len__(self):
        return len(self.clip_ids)


def load_ravdess_list(cfg, path=None, meta_path=None):
    """평가 목록. 목록 sha256이 meta의 값과 다르거나 열, 개수, 라벨이 맞지 않으면 ValueError."""
    path = Path(path) if path is not None else repo_path(LIST_PATH)
    meta_path = Path(meta_path) if meta_path is not None else repo_path(META_PATH)
    sha = sha256_file(path)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    want = meta.get("outputs_sha256", {}).get(path.name)
    if want != sha:
        raise ValueError(f"{path.name}: sha256 {sha}가 {meta_path.name}의 값 {want}와 다르다")
    with open(path, encoding="utf-8", newline="") as fp:
        reader = csv.DictReader(fp)
        if tuple(reader.fieldnames or ()) != COLUMNS:
            raise ValueError(f"{path.name}: 열 {reader.fieldnames}가 {list(COLUMNS)}와 다르다")
        rows = list(reader)
    ids = tuple(r["clip_id"] for r in rows)
    labels = tuple(int(r["label_id"]) for r in rows)
    n_classes = cfg["labels"]["num_classes"]
    if not ids or len(set(ids)) != len(ids):
        raise ValueError(f"{path.name}: clip_id가 비었거나 중복이 있다")
    if any(not 0 <= y < n_classes for y in labels):
        raise ValueError(f"{path.name}: label_id가 0~{n_classes - 1} 밖이다")
    if meta.get("counts", {}).get("final") != len(ids):
        raise ValueError(f"{path.name}: {len(ids)}행이 meta의 개수 {meta.get('counts', {}).get('final')}와 다르다")
    strong = tuple(r["strong_subset"] == "1" for r in rows)
    if meta.get("counts", {}).get("strong") != sum(strong):
        raise ValueError(f"{path.name}: strong 부분집합 {sum(strong)}개가 meta의 개수와 다르다")
    return RavdessList(path=path, sha256=sha, clip_ids=ids, wav_path=tuple(r["wav_path"] for r in rows), label=labels,
                       actor=tuple(r["actor"] for r in rows), intensity=tuple(r["intensity"] for r in rows),
                       strong=strong, n_samples=tuple(int(r["n_samples"]) for r in rows),
                       wav_sha256=tuple(r["wav_sha256"] for r in rows), meta=meta)


def ravdess_cache_dir():
    """RAVDESS 캐시 위치. 환경변수 RAVDESS_LOGMEL_CACHE_DIR가 있으면 그 값, 없으면 저장소 기준 CACHE_DIR."""
    env = os.environ.get(CACHE_DIR_ENV)
    return Path(env).resolve() if env else repo_path(CACHE_DIR).resolve()


# ---------- 명령행 ----------
def main(argv=None, *, root=None, out_root=None):
    """종료 코드. root, out_root는 테스트 전용이다 (명령행에는 없다)."""
    ap = argparse.ArgumentParser(description="RAVDESS zero-shot 평가 목록 생성과 검증 (design.md 13.2절)")
    ap.add_argument("--write", action="store_true", help="두 파일이 모두 없을 때만 새로 만든다")
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    root = Path(root) if root is not None else data_root(cfg)
    base = Path(out_root) if out_root is not None else repo_path(".")
    try:
        list_bytes, meta = build(cfg, root)
    except BuildError as e:
        print(f"FAIL [생성] {e}\n생성 조건을 어겨 멈췄다. 아무것도 쓰지 않았다.", file=sys.stderr)
        return 1
    files = outputs(list_bytes, meta)
    c, ln = meta["counts"], meta["length"]
    print(f"\n평가 목록 {c['final']:,}개: " + ", ".join(f"{k} {v}" for k, v in c["final_by_class"].items()))
    print(f"strong 부분집합 {c['strong']}개: " + ", ".join(f"{k} {v}" for k, v in c["strong_by_class"].items()))
    print(f"길이(초, 48 kHz 원본): 최소 {ln['seconds_min']:.3f}, 중앙값 {ln['seconds_p50']:.3f}, "
          f"p90 {ln['seconds_p90']:.3f}, 최대 {ln['seconds_max']:.3f}")
    print(f"{ln['max_seconds']}초를 넘어 잘리는 clip {ln['n_truncated']}개 (strong {ln['n_truncated_strong']}개): "
          + ", ".join(f"{k} {v}" for k, v in ln["n_truncated_by_class"].items()))
    print(f"2채널 파일 {len(c['stereo_files'])}개 (두 채널이 같다), 평가 목록 안 {len(c['stereo_in_final'])}개")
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


__all__ = ["BuildError", "COLUMNS", "RavdessList", "build", "check_label_map", "code_digests", "is_strong",
           "load_ravdess_list", "main", "mono_int16", "parse_name", "ravdess_cache_dir", "read_source",
           "source_digests", "target_length", "worktree_source"]

if __name__ == "__main__":
    sys.exit(main())
