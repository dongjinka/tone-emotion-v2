"""CREMA-D 음성 단독 soft label 만들기와 읽기 (docs/design.md 2절, 4절).

규칙 (design.md 2절)
  - 원본: 데이터 루트의 CREMA-D/meta/finishedResponses.csv. queryType이 1(음성 단독)인 행만 쓴다.
  - clip(clipName)마다 respEmo의 6감정(A, D, F, H, N, S) 응답 수를 센다. 행은 모두 센다 (같은 평정자의 반복 응답도
    그대로, 응답 시간 등으로 빼는 행이 없다). queryType 1 행의 respEmo가 6감정 밖이면 멈춘다.
  - p_c = 응답 수_c / 전체 응답 수 (n_votes). manifest의 clip만, manifest 순서로 쓴다. 응답이 없는 manifest clip이
    하나라도 있으면 멈춘다.
  - VoiceVote(manifest의 voice_vote)는 CREMA-D 공식 집계(응답 시간 규칙 포함)에서 왔으므로 이 다수결과 다를 수 있다.
    다른 clip 수를 meta에 적는다. 학습 정답(soft CE)은 p, SAC와 체크포인트 선택, 평가 라벨은 VoiceVote다.

파일 (manifests/)
  soft_labels.csv        clip_id, n_votes, p_A ... p_S. p는 소수점 아래 FLOAT_DIGITS자리 고정 표기
  soft_labels_meta.json  원본과 manifest의 sha256, 규칙, 개수, soft_labels.csv의 sha256. 시각과 절대 경로는 넣지 않는다
같은 입력이면 두 파일이 바이트 단위로 같다 (scripts/build_soft_labels.py의 검증 모드가 확인한다).
"""
import csv
import io
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.config import json_bytes, repo_path, sha256_bytes, sha256_file

SOFT_FORMAT = "crema_voice_soft_labels_v1"
SOURCE_REL = "CREMA-D/meta/finishedResponses.csv"   # 데이터 루트 기준
VOICE_QUERY = "1"                                   # finishedResponses.queryType: 1 음성 단독, 2 얼굴 단독, 3 시청각
FLOAT_DIGITS = 10
SUM_TOL = 1e-6                                      # 읽을 때 p 합이 1에서 벗어나도 되는 폭 (반올림 오차)
CSV_NAME = "soft_labels.csv"
RULES = (
    "원본 CREMA-D/meta/finishedResponses.csv에서 queryType이 1(음성 단독)인 행만 쓴다",
    "clipName마다 respEmo의 6감정 응답 수를 센다. 행은 모두 센다 (같은 평정자의 반복 응답 포함, 응답 시간으로 빼지 않는다)",
    "p_c = 응답 수_c / n_votes. manifest의 clip만 manifest 순서로 쓴다",
    f"p는 소수점 아래 {FLOAT_DIGITS}자리 고정 표기",
    "argmax는 같은 값이면 labels.codes 순서의 앞 감정이다",
)


class SoftLabelError(ValueError):
    """soft label 원본, 파일, meta가 규칙이나 manifest와 맞지 않는다."""


def columns(codes):
    return ("clip_id", "n_votes", *(f"p_{c}" for c in codes))


def read_manifest_votes(manifest_path):
    """manifest csv의 (clip_id 목록, {clip_id: voice_vote})."""
    with open(manifest_path, encoding="utf-8", newline="") as fp:
        rows = list(csv.DictReader(fp))
    ids = [r["clip_id"] for r in rows]
    if not ids or len(ids) != len(set(ids)):
        raise SoftLabelError(f"{manifest_path}: clip_id가 비었거나 중복이 있다")
    return ids, {r["clip_id"]: r["voice_vote"] for r in rows}


def count_votes(source_path, codes):
    """원본에서 queryType 1 행의 clip별 감정 응답 수. ({clip: [n_c]}, 행 수 요약)."""
    idx = {c: i for i, c in enumerate(codes)}
    counts, n_rows, n_voice = {}, 0, 0
    with open(source_path, encoding="utf-8", newline="") as fp:
        reader = csv.DictReader(fp)
        missing = {"clipName", "queryType", "respEmo"} - set(reader.fieldnames or ())
        if missing:
            raise SoftLabelError(f"{source_path}: 열 {sorted(missing)}가 없다")
        for row in reader:
            n_rows += 1
            if row["queryType"].strip() != VOICE_QUERY:
                continue
            n_voice += 1
            emo = row["respEmo"].strip()
            if emo not in idx:
                raise SoftLabelError(f"{source_path}: queryType 1 행의 respEmo {emo!r}가 {list(codes)} 밖이다 "
                                     f"(clip {row['clipName']!r})")
            counts.setdefault(row["clipName"].strip(), [0] * len(codes))[idx[emo]] += 1
    return counts, {"n_source_rows": n_rows, "n_voice_rows": n_voice}


def build(source_path, manifest_path, manifest_meta_path, codes, source_rel=SOURCE_REL, manifest_rel=None):
    """(csv 바이트, meta 바이트, meta dict). 규칙을 어기면 SoftLabelError."""
    codes = list(codes)
    ids, vv = read_manifest_votes(manifest_path)
    counts, rows = count_votes(source_path, codes)
    zero = [c for c in ids if sum(counts.get(c, ())) == 0]
    if zero:
        raise SoftLabelError(f"queryType 1 응답이 없는 manifest clip이 {len(zero)}개 있다 (예: {zero[:5]})")
    bad_vote = sorted({v for v in vv.values() if v not in codes})
    if bad_vote:
        raise SoftLabelError(f"manifest의 voice_vote {bad_vote}가 {codes} 밖이다")
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(columns(codes))
    n_votes, argmax_diff, not_in_plural, tied, mass = [], 0, 0, 0, np.zeros(len(codes))
    for c in ids:
        k = counts[c]
        n = sum(k)
        n_votes.append(n)
        w.writerow([c, n, *(f"{v / n:.{FLOAT_DIGITS}f}" for v in k)])
        mx = max(k)
        plural = [codes[j] for j, v in enumerate(k) if v == mx]
        tied += len(plural) > 1
        argmax_diff += plural[0] != vv[c]
        not_in_plural += vv[c] not in plural
        mass += np.asarray(k, dtype=np.float64) / n
    csv_bytes = buf.getvalue().encode("utf-8")
    source_sha = sha256_file(source_path)
    mmeta = json.loads(Path(manifest_meta_path).read_text(encoding="utf-8"))
    want_src = mmeta.get("inputs_sha256", {}).get(source_rel)
    if want_src != source_sha:
        raise SoftLabelError(f"원본 {source_rel}의 sha256 {source_sha}가 manifest_meta.json의 입력 sha256 {want_src}와 "
                             "다르다 (manifest를 만든 원본이 아니다)")
    manifest_sha = sha256_file(manifest_path)
    want_man = mmeta.get("outputs_sha256", {}).get(Path(manifest_path).name)
    if want_man != manifest_sha:
        raise SoftLabelError(f"manifest sha256 {manifest_sha}가 manifest_meta.json의 값 {want_man}와 다르다")
    nv = np.asarray(n_votes)
    in_manifest = set(ids)
    used = int(sum(sum(v) for k, v in counts.items() if k in in_manifest))
    meta = {
        "format": SOFT_FORMAT,
        "note": "scripts/build_soft_labels.py가 만든다 (docs/design.md 2절). 시각과 절대 경로는 넣지 않는다",
        "rules": list(RULES),
        "codes": codes,
        "columns": list(columns(codes)),
        "source": {"file": source_rel, "sha256": source_sha, "query_type": int(VOICE_QUERY)},
        "manifest": {"file": manifest_rel or Path(manifest_path).name, "sha256": manifest_sha},
        "outputs_sha256": {CSV_NAME: sha256_bytes(csv_bytes)},
        "counts": {
            "n_clips": len(ids),
            **rows,
            "n_voice_rows_used": used,
            "n_voice_rows_other_clips": rows["n_voice_rows"] - used,
            "n_clips_argmax_differs_from_voice_vote": int(argmax_diff),
            "n_clips_voice_vote_not_in_plurality": int(not_in_plural),
            "n_clips_tied_plurality": int(tied),
            "votes_min": int(nv.min()), "votes_mean": float(nv.mean()), "votes_median": float(np.median(nv)),
            "votes_max": int(nv.max()),
            "mean_soft_label": {c: float(m / len(ids)) for c, m in zip(codes, mass)},
        },
        "count_notes": {
            "n_clips_argmax_differs_from_voice_vote": "soft label의 argmax(같은 값이면 codes 순서의 앞)가 voice_vote와 다른 clip",
            "n_clips_voice_vote_not_in_plurality": "voice_vote가 최다 응답 감정(동률이면 그 모두)에 들지 않는 clip",
            "n_clips_tied_plurality": "최다 응답 감정이 둘 이상인 clip",
        },
    }
    return csv_bytes, json_bytes(meta), meta


@dataclass(frozen=True)
class SoftLabels:
    path: Path
    sha256: str
    clip_ids: tuple
    probs: np.ndarray          # [N, num_classes] float32, clip_ids 순
    n_votes: np.ndarray        # [N] int64

    def __post_init__(self):
        object.__setattr__(self, "_row", {c: i for i, c in enumerate(self.clip_ids)})

    def of(self, clip_id):
        i = self._row.get(clip_id)
        if i is None:
            raise KeyError(f"soft label이 없는 clip: {clip_id}")
        return self.probs[i]


def load_soft_labels(cfg, manifest, path=None, meta_path=None, verify_meta=True):
    """soft_labels.csv를 읽는다. clip 목록이 manifest와 같은 순서로 같아야 한다.

    verify_meta가 True면 meta의 outputs_sha256과 파일 sha256, meta의 manifest sha256과 manifest.sha256을 대조한다
    (합성 manifest를 쓰는 테스트만 False). p는 0 이상이고 행 합이 1에서 SUM_TOL 안이어야 한다. 어기면 SoftLabelError.
    """
    path = Path(path) if path is not None else repo_path(cfg["data"]["soft_labels"])
    sha = sha256_file(path)
    codes = list(cfg["labels"]["codes"])
    if verify_meta:
        mp = Path(meta_path) if meta_path is not None else repo_path(cfg["data"]["soft_labels_meta"])
        meta = json.loads(mp.read_text(encoding="utf-8"))
        if meta.get("format") != SOFT_FORMAT or meta.get("codes") != codes:
            raise SoftLabelError(f"{mp}: 형식 {meta.get('format')!r}나 codes {meta.get('codes')}가 설정과 다르다")
        if meta.get("outputs_sha256", {}).get(path.name) != sha:
            raise SoftLabelError(f"{path.name}: sha256 {sha}가 {mp.name}의 값과 다르다")
        if meta.get("manifest", {}).get("sha256") != manifest.sha256:
            raise SoftLabelError(f"{mp.name}의 manifest sha256이 지금 manifest와 다르다")
    with open(path, encoding="utf-8", newline="") as fp:
        reader = csv.reader(fp)
        head = next(reader, None)
        rows = list(reader)
    if head is None or tuple(head) != columns(codes):
        raise SoftLabelError(f"{path}: 열 {head}가 {list(columns(codes))}와 다르다")
    ids = tuple(r[0] for r in rows)
    if ids != tuple(manifest.clip_ids):
        raise SoftLabelError(f"{path}: clip 목록이 manifest와 같은 순서로 같지 않다")
    try:
        n = np.array([int(r[1]) for r in rows], dtype=np.int64)
        p = np.array([[float(v) for v in r[2:]] for r in rows], dtype=np.float64)
    except (ValueError, IndexError) as e:
        raise SoftLabelError(f"{path}: 값을 읽을 수 없다 ({e})") from e
    if p.shape != (len(ids), len(codes)) or not np.isfinite(p).all() or (p < 0).any() or (n < 1).any():
        raise SoftLabelError(f"{path}: p는 0 이상의 유한한 값, n_votes는 1 이상이어야 한다")
    err = float(np.abs(p.sum(1) - 1.0).max())
    if err > SUM_TOL:
        raise SoftLabelError(f"{path}: 행 합이 1에서 {err:.3g} 벗어난다 (허용 {SUM_TOL})")
    return SoftLabels(path=path, sha256=sha, clip_ids=ids, probs=p.astype(np.float32), n_votes=n)


__all__ = ["CSV_NAME", "FLOAT_DIGITS", "SOFT_FORMAT", "SOURCE_REL", "SoftLabelError", "SoftLabels", "build",
           "columns", "count_votes", "load_soft_labels", "read_manifest_votes"]
