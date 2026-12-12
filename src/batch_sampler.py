"""Speaker-aware batch sampler와 batch plan (docs/design.md 2절, 4절, 7절).

batch plan은 v1에서 만들어 고정한 파일(manifests/batch_plans/, 45 epoch 분량)을 그대로 읽고, 학습은 앞 training.epochs개만
쓴다 (design.md 2절). 파일의 epoch 수는 설정의 sampler.plan_epochs다. 아래 규칙은 그 파일을 만든 규칙이며 바꾸지 않는다.

batch 만들기
  - 그 fold의 train clip만으로 (화자, label_id) cell을 만든다. val, test clip이 들어오면 LeakageError.
  - 구성은 설정의 (n_speakers, n_emotions) 다음 fallback 순서다 (기본 (6, 4), (6, 3), (6, 2), (4, 3), (4, 2)).
    구성마다 모든 감정 조합에 대해 그 감정의 cell이 모두 있는 train 화자를 모으고, 그 화자가 구성의 화자 수 이상인
    조합이 하나라도 있는 첫 구성을 쓴다. 어떤 구성도 안 되면 RuntimeError.
    cell은 비지 않고 소진되면 다시 채워지므로 고를 수 있는 조합은 plan 내내 같다. 그래서 한 plan은 구성 하나만 쓴다.
  - batch 하나는 감정 조합 하나와 화자 n명의 직사각형이고 cell마다 clip 하나를 뽑는다. 화자 2명 이상, 감정 2개 이상.
  - batch를 만든 직후 같은 clip 중복이 없는지, 모든 anchor에 positive와 negative가 있는지 확인한다.
    anchor 검사는 SAC와 같은 mask 함수(src.losses.sac_masks)를 쓴다.
의사코드가 정하지 않은 부분 (v1 감사의 모의 실행과 같은 선택)
  - 클래스 노출과 화자 노출은 epoch마다 0으로 되돌린다.
  - cell queue는 plan 전체(모든 epoch)에 걸쳐 이어진다. cell의 clip을 섞은 순서대로 끝까지 쓰고 소진되었을 때만 다시 섞는다.
  - 감정 조합은 이번 epoch 클래스 노출 합이 가장 작은 조합 가운데 무작위, batch 안 순서는 섞는다.
  - epoch당 step 수는 ceil(train clip 수 / (n_speakers * n_emotions)), epoch 수는 sampler.plan_epochs (곁파일의 규칙 문구는
    plan을 만들 때의 이름인 training.epochs로 남아 있다).
화자 선택 (설정 sampler.speaker_order). 두 규칙 모두 감정 조합 es의 후보 화자(정렬)를 섞은 뒤 아래 기준의 오름차순으로
안정 정렬해 앞에서부터 고른다. 기준이 같은 화자의 순서는 무작위다. 다른 부분과 난수 호출의 종류, 순서는 같다.
  - reuse_aware (채택): (이번 epoch 출현 수 // sampler.speaker_band_width, r(s)).
    출현 수는 이번 epoch에 그 화자가 들어간 batch 수이고 epoch마다 0으로 되돌린다.
    r(s) = max over e in es of (drawn[(s, e)] + 1) / cell (s, e)의 크기. drawn[cell]은 plan 시작부터 그 cell에서 뽑은
    clip 수이며 epoch가 바뀌어도, cell queue를 다시 섞어도 0으로 되돌리지 않는다. r은 Fraction으로 정확히 비교한다.
  - least_exposed (옛 규칙, 보존용): 이번 epoch 화자 노출 수(clip 수).
난수는 학습 seed와 "{rng_stream}/fold_{fold_id}"에서 만든 seed(src.models.derive_seed)로 초기화한 전용
random.Random만 쓴다. 전역 난수 상태(random, numpy, torch)는 바꾸지 않는다.

batch plan 파일 (fold와 seed마다 한 쌍. 모델 종류는 이름과 내용에 넣지 않는다. A와 B가 같은 파일을 읽는다)
  fold{f}_seed{s}.npy   int16 little endian [epochs, steps_per_epoch, width]. 값은 manifest 행 번호(0부터, 머리글 제외).
                        batch 하나는 앞에서부터 채우고 남은 칸은 -1이다 (fallback으로 크기가 달라질 수 있다).
                        width는 구성 가운데 가장 큰 batch 크기(기본 24)다.
  fold{f}_seed{s}.json  곁파일. 데이터 sha256, manifest sha256, fold 파일 sha256, train clip 목록 sha256, seed, fold,
                        epoch 수, step 수, sampler 설정, 규칙, 중단 기준, 통계. 시각과 경로는 넣지 않는다.
같은 플랫폼과 같은 입력이면 두 파일이 바이트 단위로 같다 (만드는 쪽과 scripts/build_batch_plans.py의 검증 모드가 확인).
plan은 이 Mac에서 만들고 학습 인스턴스에서 읽으므로 읽는 쪽(load_batch_plan)은 npy 재직렬화 바이트나 float 끝자리에
기대지 않는다.

val 진단용 고정 batch (build_eval_batches, design.md 7절): val 화자의 clip으로 같은 규칙(화자 6명 x 감정 4개, cell마다
clip 하나, fallback 없음)의 batch를 한 epoch 분량(ceil(val clip 수 / 24)개) 만든다. 난수는 학습 seed와
"{diagnostics.val_batches_stream}/fold_{fold_id}"에서 만든 전용 random.Random이다. A와 B가 같은 batch를 받는다.
구성을 만들 수 없으면 None을 돌려준다 (진단을 기록하지 않고 학습은 이어 간다). 학습과 선택에 쓰지 않는다.
데이터는 파일 바이트의 sha256과 배열 값으로, 곁파일은 다시 계산한 내용과 값 단위로(float만 허용 오차) 대조한다.
"""
import io
import itertools
import json
import math
import random
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Sampler

from src.audio_features import LeakageError, clip_list_sha256
from src.config import json_bytes, sha256_bytes
from src.losses import sac_pair_counts
from src.models import derive_seed

PLAN_FORMAT = "speaker_aware_batch_plan_v2"
PLAN_DTYPE = "<i2"
PAD = -1
META_FLOAT_TOL = 1e-9  # 곁파일의 float 통계를 다시 계산한 값과 대조할 때의 상대, 절대 허용 오차
SPEAKER_ORDERS = ("reuse_aware", "least_exposed")  # sampler.speaker_order가 가질 수 있는 값
# GENERATOR, RULES, SPEAKER_RULES 문구는 곁파일에 들어가 읽기 검사에서 대조되므로 plan 고정 뒤 고치면 기존 plan이 모두
# 거부된다.
GENERATOR = "Python random.Random (MT19937). choice와 shuffle만 쓴다"
# 곁파일의 rules는 RULES의 감정 조합 문구 다음에 SPEAKER_RULES[speaker_order]를 넣은 목록이다 (_rules).
SPEAKER_RULES = {
    "reuse_aware": "화자: 후보 화자(정렬)를 섞은 뒤 (이번 epoch 출현 수 // speaker_band_width, r)로 안정 정렬해 앞에서부터 "
                   "고른다 (동률은 무작위). 출현 수는 이번 epoch에 그 화자가 들어간 batch 수이고 epoch마다 0으로 "
                   "되돌린다. r은 감정 조합의 감정 e마다 (그 cell에서 plan 시작부터 뽑은 clip 수 + 1) / cell 크기를 구한 "
                   "최댓값이며 유리수(Fraction)로 정확히 비교한다. 뽑은 clip 수는 epoch가 바뀌거나 cell을 다시 섞어도 "
                   "이어진다",
    "least_exposed": "화자: 후보 화자(정렬)를 섞은 뒤 이번 epoch 노출 수(clip 수)로 안정 정렬해 앞에서부터 고른다 "
                     "(동률은 무작위)",
}
RULES = (
    "cell: 그 fold의 train clip만으로 (화자, label_id)별 manifest 행 번호 목록을 만든다",
    "구성: sampler.configs 순서로, 그 감정의 cell이 모두 있는 train 화자가 구성의 화자 수 이상인 감정 조합이 하나라도 있는 "
    "첫 구성을 쓴다. cell은 소진되면 다시 채워지므로 plan 내내 같은 구성이다",
    "감정 조합: 이번 epoch 클래스 노출 합이 가장 작은 조합 가운데 무작위 (choice, 후보는 itertools.combinations 순)",
    "clip: cell마다 섞은 순서를 끝까지 쓰고 소진되었을 때만 다시 섞는다. 이 순서는 epoch를 넘어 plan 전체에 이어진다",
    "노출: 클래스 노출과 화자 노출은 epoch마다 0으로 되돌린다",
    "batch 순서: 고른 화자 순, 감정 조합 순으로 뽑은 뒤 섞는다",
    "길이: steps_per_epoch = ceil(train clip 수 / (n_speakers * n_emotions)), epochs = training.epochs",
    "난수: random.Random(derive_seed(seed, rng.stream_key)). 호출 순서는 batch마다 choice(감정 조합), shuffle(화자), "
    "shuffle(cell을 처음 쓰거나 소진되었을 때), shuffle(batch)",
    "검사: batch마다 같은 clip 중복이 없고, src.losses.sac_masks로 센 |P|와 |N|이 모든 anchor에서 0보다 크다",
)


def _rules(speaker_order):
    """곁파일의 rules. 규칙에 따라 화자 문구만 다르다."""
    return [*RULES[:3], SPEAKER_RULES[speaker_order], *RULES[3:]]


class BatchPlanError(RuntimeError):
    """batch plan이 변조되었거나 현재 설정, manifest, fold, Dataset과 맞지 않는다."""


class SamplerStopError(RuntimeError):
    """중단 기준을 채우지 못했다. plan을 쓰지 않는다."""


# ---------- 설정 ----------
def sampler_settings(cfg):
    """plan을 정하는 설정 값 (sampler 절과 labels.num_classes). 경로(batch_plans_dir)는 넣지 않는다. 어기면 ValueError.

    speaker_order는 SPEAKER_ORDERS 가운데 하나다. reuse_aware이면 speaker_band_width는 1 이상의 정수(bool 불가)이고,
    least_exposed이면 설정에 값이 있어도 speaker_band_width를 None으로 돌려준다 (옛 규칙의 plan이 폭 값에 따라 달라 보이지
    않게).
    """
    s = cfg["sampler"]
    n_cls = int(cfg["labels"]["num_classes"])
    configs = [[s["n_speakers"], s["n_emotions"]]] + [list(p) for p in s["fallback"]]
    min_spk, min_emo = s["min_speakers"], s["min_emotions"]
    ints = [v for c in configs for v in c] + [min_spk, min_emo, s["stop_min_batch_size"]]
    problems = []
    if any(len(c) != 2 for c in configs) or not all(isinstance(v, int) and not isinstance(v, bool) for v in ints):
        problems.append("구성과 최솟값은 정수이고 구성은 (화자 수, 감정 수)다")
    else:
        if min_spk < 2 or min_emo < 2:
            problems.append("min_speakers와 min_emotions는 2 이상이다")
        if any(a < min_spk or b < min_emo or b > n_cls for a, b in configs):
            problems.append(f"모든 구성은 화자 {min_spk}명 이상, 감정 {min_emo}개 이상 {n_cls}개 이하다")
        if len({tuple(c) for c in configs}) != len(configs):
            problems.append("구성이 중복된다")
        if s["stop_min_batch_size"] < 1:
            problems.append("stop_min_batch_size는 1 이상이다")
    frac = s["stop_min_fraction"]
    if isinstance(frac, bool) or not isinstance(frac, (int, float)) or not 0 < frac <= 1:
        problems.append("stop_min_fraction은 0보다 크고 1 이하다")
    if not isinstance(s.get("rng_stream"), str) or not s["rng_stream"]:
        problems.append("rng_stream은 비지 않은 문자열이다")
    order, band = s.get("speaker_order"), s.get("speaker_band_width")
    if not isinstance(order, str) or order not in SPEAKER_ORDERS:
        problems.append(f"speaker_order는 {' 또는 '.join(SPEAKER_ORDERS)}다: {order!r}")
    elif order == "reuse_aware" and (isinstance(band, bool) or not isinstance(band, int) or band < 1):
        problems.append(f"reuse_aware의 speaker_band_width는 1 이상의 정수다: {band!r}")
    if problems:
        raise ValueError(f"sampler 설정이 규칙에 맞지 않는다: {problems}")
    return {
        "n_speakers": s["n_speakers"], "n_emotions": s["n_emotions"], "fallback": [list(p) for p in s["fallback"]],
        "configs": configs, "target_batch_size": s["n_speakers"] * s["n_emotions"],
        "width": max(a * b for a, b in configs), "min_speakers": min_spk, "min_emotions": min_emo,
        "stop_min_batch_size": s["stop_min_batch_size"], "stop_min_fraction": float(frac),
        "rng_stream": s["rng_stream"], "num_classes": n_cls,
        "speaker_order": order, "speaker_band_width": band if order == "reuse_aware" else None,
    }


def _epochs(cfg, epochs):
    """plan의 epoch 수. epochs가 None이면 설정의 sampler.plan_epochs (고정 plan 파일의 길이)."""
    e = cfg["sampler"]["plan_epochs"] if epochs is None else epochs
    if isinstance(e, bool) or not isinstance(e, int) or e < 1:
        raise ValueError(f"epoch 수는 1 이상의 정수다: {e}")
    return e


def _seed(seed):
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError(f"seed는 0 이상의 정수다: {seed}")
    return int(seed)


# ---------- fold 색인 ----------
@dataclass(frozen=True)
class _FoldIndex:
    fold_id: int
    n_rows: int
    train_rows: np.ndarray      # 오름차순 manifest 행 번호
    row_label: np.ndarray       # manifest 행별 label_id
    row_speaker: np.ndarray     # manifest 행별 화자 번호 (manifest 전체 화자를 정렬한 순서)
    train_speaker_codes: np.ndarray
    train_clip_list_sha256: str


def _fold_index(manifest, fold):
    n = len(manifest)
    if n > np.iinfo(np.int16).max:
        raise ValueError(f"manifest {n}행은 int16 행 번호로 나타낼 수 없다")
    code = {s: i for i, s in enumerate(sorted(manifest.speakers))}
    row_label = np.array([manifest.label[c] for c in manifest.clip_ids], dtype=np.int64)
    row_speaker = np.array([code[manifest.speaker[c]] for c in manifest.clip_ids], dtype=np.int64)
    train_ids = manifest.clips_of(fold.train)
    if not train_ids:
        raise ValueError(f"fold {fold.fold_id}: train clip이 없다")
    row_of = {c: i for i, c in enumerate(manifest.clip_ids)}
    return _FoldIndex(fold_id=fold.fold_id, n_rows=n, train_rows=np.array(sorted(row_of[c] for c in train_ids)),
                      row_label=row_label, row_speaker=row_speaker,
                      train_speaker_codes=np.array(sorted(code[s] for s in fold.train)),
                      train_clip_list_sha256=clip_list_sha256(train_ids))


def make_cells(manifest, fold, clip_ids, role="train"):
    """role(기본 train) clip -> {(화자, label_id): [manifest 행 번호, 오름차순]} (키 정렬).

    clip이 manifest 밖이면 ManifestError, 그 fold의 role 화자가 아니면 LeakageError, 중복이 있으면 ValueError.
    role이 test면 LeakageError (test로는 batch를 만들지 않는다).
    """
    if role not in ("train", "val"):
        raise LeakageError(f"batch는 train이나 val 화자로만 만든다: {role}")
    ids = list(clip_ids)
    if not ids or len(set(ids)) != len(ids):
        raise ValueError(f"fold {fold.fold_id}: clip 목록이 비었거나 중복이 있다")
    allowed = fold.speakers(role)
    bad = [(c, fold.role_of(manifest.speaker_of(c))) for c in ids if manifest.speaker_of(c) not in allowed]
    if bad:
        raise LeakageError(f"fold {fold.fold_id}: {role}이 아닌 clip {len(bad)}개가 sampler에 들어오려 한다 "
                           f"(예: {bad[:3]})")
    held = [c for c in ids if c in manifest.held_out]
    if held:
        raise LeakageError(f"fold {fold.fold_id}: E1 평가 문장 clip {len(held)}개가 sampler에 들어오려 한다 (예: {held[:3]})")
    row_of = {c: i for i, c in enumerate(manifest.clip_ids)}
    cells = {}
    for c in ids:
        cells.setdefault((manifest.speaker_of(c), manifest.label_of(c)), []).append(row_of[c])
    return {k: sorted(v) for k, v in sorted(cells.items())}


def feasible_configs(cells, settings):
    """구성 순서대로 (화자 수, 감정 수, [(감정 조합, 그 감정의 cell이 모두 있는 화자 목록)])."""
    speakers = sorted({s for s, _ in cells})
    out = []
    for n_spk, n_emo in settings["configs"]:
        cands = []
        for es in itertools.combinations(range(settings["num_classes"]), n_emo):
            el = [s for s in speakers if all((s, e) in cells for e in es)]
            if len(el) >= n_spk:
                cands.append((es, el))
        out.append((n_spk, n_emo, cands))
    return out


def choose_config(cells, settings):
    """쓸 수 있는 첫 구성 (화자 수, 감정 수, 후보). 없으면 RuntimeError."""
    for n_spk, n_emo, cands in feasible_configs(cells, settings):
        if cands:
            return n_spk, n_emo, cands
    raise RuntimeError(f"어떤 구성 {settings['configs']}으로도 speaker x emotion batch를 만들 수 없다. "
                       "라벨과 화자별 support를 감사한다")


def check_batch(rows, row_label, row_speaker):
    """batch 하나(manifest 행 번호)의 검사. 같은 clip 중복이 없고 모든 anchor에 positive와 negative가 있다.

    어기면 RuntimeError. |P|, |N|은 SAC와 같은 mask 함수로 센다.
    """
    if len(set(rows)) != len(rows):
        raise RuntimeError(f"batch 안에 같은 clip이 두 번 있다: {rows}")
    idx = np.asarray(rows, dtype=np.int64)
    p, n = sac_pair_counts(torch.from_numpy(row_label[idx]), torch.from_numpy(row_speaker[idx]))
    if not bool(((p > 0) & (n > 0)).all()):
        raise RuntimeError(f"positive나 negative가 없는 anchor가 있다: |P| {p.tolist()}, |N| {n.tolist()}")


# ---------- 생성 ----------
def _reuse_ratio(drawn, cells, speaker, emotions):
    """reuse_aware의 r(s) = max over e in emotions of (drawn[(s, e)] + 1) / len(cells[(s, e)]).

    최댓값은 정수 교차 곱으로 고르고 Fraction으로 돌려준다. 부동소수점을 거치지 않는다.
    """
    num, den = 0, 1
    for e in emotions:
        n, d = drawn[(speaker, e)] + 1, len(cells[(speaker, e)])
        if n * den > num * d:
            num, den = n, d
    return Fraction(num, den)


def _generate(cells, settings, rng, epochs, steps, row_label, row_speaker):
    n_spk, _, cands = choose_config(cells, settings)
    speakers = sorted({s for s, _ in cells})
    rule, band = settings["speaker_order"], settings["speaker_band_width"]
    queue = {}
    drawn = dict.fromkeys(cells, 0)  # plan 시작부터 cell마다 뽑은 clip 수. epoch나 queue를 다시 섞어도 되돌리지 않는다

    def draw(cell):
        q = queue.get(cell)
        if q is None or q[1] == len(q[0]):
            order = list(cells[cell])
            rng.shuffle(order)
            q = queue[cell] = [order, 0]
        q[1] += 1
        drawn[cell] += 1
        return q[0][q[1] - 1]

    out = np.full((epochs, steps, settings["width"]), PAD, dtype=PLAN_DTYPE)
    for ep in range(epochs):
        cls_exp = [0] * settings["num_classes"]
        spk_exp = dict.fromkeys(speakers, 0)  # 이번 epoch 화자 노출 수 (clip 수)
        spk_app = dict.fromkeys(speakers, 0)  # 이번 epoch 화자 출현 수 (그 화자가 들어간 batch 수)
        for st in range(steps):
            scores = [sum(cls_exp[e] for e in es) for es, _ in cands]
            lo = min(scores)
            es, el = rng.choice([c for c, sc in zip(cands, scores) if sc == lo])
            order = list(el)
            rng.shuffle(order)
            if rule == "least_exposed":
                order.sort(key=spk_exp.__getitem__)
            else:
                order.sort(key=lambda s: (spk_app[s] // band, _reuse_ratio(drawn, cells, s, es)))
            batch = []
            for s in order[:n_spk]:
                spk_app[s] += 1
                for e in es:
                    batch.append(draw((s, e)))
                    cls_exp[e] += 1
                    spk_exp[s] += 1
            rng.shuffle(batch)
            check_batch(batch, row_label, row_speaker)
            out[ep, st, :len(batch)] = batch
    return out


# ---------- 검사와 통계 ----------
def _summarize(batches, fi, settings, manifest, fold, class_names):
    """plan 배열 [epochs, steps, width]를 검사하고 통계를 낸다. 만드는 쪽과 읽는 쪽이 같이 쓴다.

    형식이 어긋나면 BatchPlanError, train이 아닌 clip이 있으면 LeakageError.
    """
    n_ep, n_st, width = batches.shape
    flat = batches.reshape(n_ep * n_st, width).astype(np.int64)
    present = flat != PAD
    sizes = present.sum(1)
    if not np.array_equal(present, np.arange(width)[None, :] < sizes[:, None]):
        raise BatchPlanError("batch 안의 빈칸(-1)이 뒤쪽에만 있지 않다")
    if (sizes == 0).any():
        raise BatchPlanError("빈 batch가 있다")
    entries = flat[present]
    if entries.min() < 0 or entries.max() >= fi.n_rows:
        raise BatchPlanError(f"manifest 행 번호 범위(0~{fi.n_rows - 1}) 밖의 값이 있다")
    not_train = np.unique(entries[~np.isin(entries, fi.train_rows)])
    if not_train.size:
        ex = [(manifest.clip_ids[r], fold.role_of(manifest.speaker_of(manifest.clip_ids[r]))) for r in not_train[:3]]
        raise LeakageError(f"fold {fold.fold_id}: train이 아닌 clip {not_train.size}개가 batch plan에 있다 (예: {ex})")

    n_cls = settings["num_classes"]
    configs = {tuple(c) for c in settings["configs"]}
    n_s_all = np.zeros(len(flat), dtype=np.int64)
    n_e_all = np.zeros(len(flat), dtype=np.int64)
    valid_frac = np.zeros(len(flat))
    pos_total = neg_total = 0
    for size in np.unique(sizes):
        idx = np.flatnonzero(sizes == size)
        rows = flat[idx, :size]
        if (np.diff(np.sort(rows, 1), axis=1) == 0).any():
            raise BatchPlanError("batch 안에 같은 clip이 두 번 있다")
        lab, spk = fi.row_label[rows], fi.row_speaker[rows]
        n_s = 1 + (np.diff(np.sort(spk, 1), axis=1) != 0).sum(1)
        n_e = 1 + (np.diff(np.sort(lab, 1), axis=1) != 0).sum(1)
        cell_dup = (np.diff(np.sort(spk * n_cls + lab, 1), axis=1) == 0).any(1)
        if cell_dup.any() or (n_s * n_e != size).any():
            raise BatchPlanError("화자 x 감정 직사각형(cell마다 clip 하나)이 아닌 batch가 있다")
        bad = sorted({(int(a), int(b)) for a, b in zip(n_s, n_e)} - configs)
        if bad:
            raise BatchPlanError(f"설정에 없는 구성의 batch가 있다: {bad}")
        p, n = sac_pair_counts(torch.from_numpy(lab), torch.from_numpy(spk))
        p, n = p.numpy(), n.numpy()
        valid_frac[idx] = ((p > 0) & (n > 0)).mean(1)
        pos_total += int(p.sum())
        neg_total += int(n.sum())
        n_s_all[idx], n_e_all[idx] = n_s, n_e

    n_batches, n_train = len(flat), fi.train_rows.size
    cfg_counts = {f"{a}x{b}": int(((n_s_all == a) & (n_e_all == b)).sum()) for a, b in settings["configs"]}
    exp_counts = np.bincount(fi.row_label[entries], minlength=n_cls)
    nat_counts = np.bincount(fi.row_label[fi.train_rows], minlength=n_cls)
    draws = np.bincount(entries, minlength=fi.n_rows)[fi.train_rows]
    never = fi.train_rows[draws == 0]
    never_by_class = np.bincount(fi.row_label[never], minlength=n_cls)
    coverage = [float(np.unique(b[b != PAD]).size / n_train) for b in batches.reshape(n_ep, n_st * width)]
    spk_draws = np.bincount(fi.row_speaker[entries], minlength=int(fi.row_speaker.max()) + 1)[fi.train_speaker_codes]
    return {
        "n_batches": n_batches,
        "config_counts": cfg_counts,
        "config_share": {k: v / n_batches for k, v in cfg_counts.items()},
        "batch_size_counts": {str(k): v for k, v in sorted(Counter(sizes.tolist()).items())},
        "mean_batch_size": float(sizes.mean()),
        "share_batch_size_ge_stop_min": float((sizes >= settings["stop_min_batch_size"]).mean()),
        "valid_anchor_fraction_mean": float(valid_frac.mean()),
        "valid_anchor_fraction_min": float(valid_frac.min()),
        "all_anchors_valid": bool((valid_frac == 1.0).all()),
        "mean_positive_count": pos_total / entries.size,
        "mean_negative_count": neg_total / entries.size,
        "samples_per_epoch": entries.size / n_ep,
        "class_exposure_counts": {c: int(v) for c, v in zip(class_names, exp_counts)},
        "class_exposure_share": {c: float(v / entries.size) for c, v in zip(class_names, exp_counts)},
        "natural_class_share": {c: float(v / n_train) for c, v in zip(class_names, nat_counts)},
        "coverage_by_epoch": coverage,
        "coverage_mean": float(np.mean(coverage)),
        "coverage_min": min(coverage),
        "coverage_max": max(coverage),
        "n_never_drawn": int(never.size),
        "never_drawn_share": float(never.size / n_train),
        "never_drawn_by_class": {c: int(v) for c, v in zip(class_names, never_by_class)},
        "draws_per_clip": {"min": int(draws.min()), "median": float(np.median(draws)), "max": int(draws.max())},
        "n_train_speakers": int(fi.train_speaker_codes.size),
        "n_train_speakers_never_drawn": int((spk_draws == 0).sum()),
        "speaker_draw_share_min": float(spk_draws.min() / entries.size),
        "speaker_draw_share_max": float(spk_draws.max() / entries.size),
    }


def _stop_criterion(stats, settings):
    """학습 batch의 stop_min_fraction 이상이 크기 stop_min_batch_size 이상이고 모든 anchor가 유효해야 한다."""
    share = stats["share_batch_size_ge_stop_min"]
    return {"min_batch_size": settings["stop_min_batch_size"], "min_fraction": settings["stop_min_fraction"],
            "share_batch_size_ge_min": share, "all_anchors_valid": stats["all_anchors_valid"],
            "passed": bool(share >= settings["stop_min_fraction"] and stats["all_anchors_valid"])}


# ---------- plan ----------
def plan_file_names(fold_id, seed):
    """(데이터 파일 이름, 곁파일 이름)."""
    return f"fold{fold_id}_seed{seed}.npy", f"fold{fold_id}_seed{seed}.json"


def _npy_bytes(arr):
    buf = io.BytesIO()
    np.lib.format.write_array(buf, np.ascontiguousarray(arr, dtype=PLAN_DTYPE), version=(1, 0), allow_pickle=False)
    return buf.getvalue()


@dataclass(frozen=True, eq=False)
class BatchPlan:
    """fold와 seed 하나의 batch plan. batches [epochs, steps_per_epoch, width] int16 (읽기 전용, 빈칸 -1)."""
    fold_id: int
    seed: int
    epochs: int
    steps_per_epoch: int
    batches: np.ndarray
    meta: dict
    data_bytes: bytes
    meta_bytes: bytes
    clip_ids: tuple             # manifest 행 번호 -> clip_id
    row_label: tuple            # manifest 행 번호 -> label_id
    row_speaker: tuple          # manifest 행 번호 -> speaker_id (문자열)
    train_rows: tuple

    @property
    def manifest_sha256(self):
        return self.meta["manifest_sha256"]

    @property
    def train_clip_list_sha256(self):
        return self.meta["train_clip_list_sha256"]

    def _check_epoch(self, epoch):
        if isinstance(epoch, bool) or not isinstance(epoch, (int, np.integer)) or not 0 <= epoch < self.epochs:
            raise ValueError(f"epoch는 0~{self.epochs - 1}의 정수다: {epoch}")

    def rows(self, epoch):
        """epoch 하나의 batch들 (manifest 행 번호 목록)."""
        self._check_epoch(epoch)
        return [[int(r) for r in b[b != PAD]] for b in self.batches[epoch]]

    def clip_batches(self, epoch):
        """epoch 하나의 batch들 (clip_id 목록)."""
        return [[self.clip_ids[r] for r in b] for b in self.rows(epoch)]

    def files(self, out_dir):
        """{경로: 바이트}. src.config.write_or_check로 쓴다."""
        data_name, meta_name = plan_file_names(self.fold_id, self.seed)
        return {Path(out_dir) / data_name: self.data_bytes, Path(out_dir) / meta_name: self.meta_bytes}


def _make_meta(fi, settings, manifest, fold, seed, epochs, steps, shape, data_sha256, stats, stop):
    """곁파일 내용. data_sha256은 데이터 파일 바이트의 sha256이다."""
    key = f"{settings['rng_stream']}/fold_{fold.fold_id}"
    return {
        "note": "speaker-aware batch plan. src/batch_sampler.py가 만든다. 모델 A와 B가 같은 파일을 읽는다. "
                "시각과 경로는 넣지 않는다",
        "format": PLAN_FORMAT,
        "layout": f"데이터 파일 {plan_file_names(fold.fold_id, seed)[0]}: {PLAN_DTYPE} [epochs, steps_per_epoch, width]. "
                  "값은 manifest 행 번호(0부터, 머리글 제외). batch는 앞에서부터 채우고 남은 칸은 -1",
        "fold_id": fold.fold_id,
        "seed": seed,
        "rng": {"generator": GENERATOR, "stream": settings["rng_stream"], "stream_key": key,
                "derived_seed": derive_seed(seed, key)},
        "data": {"dtype": PLAN_DTYPE, "shape": list(shape), "pad_value": PAD, "sha256": data_sha256},
        "manifest_sha256": manifest.sha256,
        "fold_file_sha256": fold.sha256,
        "train_clip_list_sha256": fi.train_clip_list_sha256,
        "n_manifest_rows": fi.n_rows,
        "n_train_clips": int(fi.train_rows.size),
        "n_train_speakers": int(fi.train_speaker_codes.size),
        "epochs": epochs,
        "steps_per_epoch": steps,
        "n_batches": epochs * steps,
        "sampler": {k: settings[k] for k in ("n_speakers", "n_emotions", "fallback", "configs", "target_batch_size",
                                             "width", "min_speakers", "min_emotions", "stop_min_batch_size",
                                             "stop_min_fraction", "rng_stream", "num_classes", "speaker_order",
                                             "speaker_band_width")},
        "rules": _rules(settings["speaker_order"]),
        "stop_criterion": stop,
        "stats": stats,
        **({"clip_filter": manifest.clip_filter} if manifest.clip_filter is not None else {}),  # E1만 (v2 meta는 그대로)
    }


def _plan(batches, fi, manifest, fold, seed, epochs, steps, meta, data_bytes, meta_bytes):
    view = np.ascontiguousarray(batches, dtype=PLAN_DTYPE).copy()
    view.setflags(write=False)
    return BatchPlan(fold_id=fold.fold_id, seed=seed, epochs=epochs, steps_per_epoch=steps, batches=view, meta=meta,
                     data_bytes=data_bytes, meta_bytes=meta_bytes, clip_ids=tuple(manifest.clip_ids),
                     row_label=tuple(int(v) for v in fi.row_label),
                     row_speaker=tuple(manifest.speaker[c] for c in manifest.clip_ids),
                     train_rows=tuple(int(r) for r in fi.train_rows))


def _diff_values(a, b, path=""):
    """곁파일 값 대조. 어긋난 위치 목록을 돌려준다.

    float끼리만 허용 오차(상대, 절대 META_FLOAT_TOL)로 비교한다. 정수, 문자열, bool, None은 타입과 값이 정확히 같아야 하고
    dict는 키 집합이, list는 길이가 같아야 한다. 다른 플랫폼과 numpy 버전에서 float 끝자리만 다른 경우를 받아들이기 위해서다.
    """
    here = path or "(최상위)"
    if isinstance(a, dict) and isinstance(b, dict):
        out = [f"{here} 키 {sorted(set(a) ^ set(b))}"] if set(a) != set(b) else []
        for k in sorted(set(a) & set(b)):
            out += _diff_values(a[k], b[k], f"{path}.{k}" if path else k)
        return out
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return [f"{here} 길이 {len(a)} != {len(b)}"]
        return [d for i, (x, y) in enumerate(zip(a, b)) for d in _diff_values(x, y, f"{path}[{i}]")]
    if type(a) is float and type(b) is float:
        return [] if math.isclose(a, b, rel_tol=META_FLOAT_TOL, abs_tol=META_FLOAT_TOL) else [here]
    return [] if type(a) is type(b) and a == b else [here]


def build_batch_plan(cfg, manifest, fold, seed, epochs=None):
    """fold의 train clip 전체로 batch plan을 만든다. epochs가 None이면 sampler.plan_epochs.

    중단 기준을 채우지 못하면 SamplerStopError, 어떤 구성도 못 만들면 RuntimeError. 파일은 쓰지 않는다.
    """
    settings = sampler_settings(cfg)
    epochs, seed = _epochs(cfg, epochs), _seed(seed)
    fi = _fold_index(manifest, fold)
    cells = make_cells(manifest, fold, manifest.clips_of(fold.train))
    steps = math.ceil(fi.train_rows.size / settings["target_batch_size"])
    rng = random.Random(derive_seed(seed, f"{settings['rng_stream']}/fold_{fold.fold_id}"))
    batches = _generate(cells, settings, rng, epochs, steps, fi.row_label, fi.row_speaker)
    stats = _summarize(batches, fi, settings, manifest, fold, cfg["labels"]["class_names"])
    stop = _stop_criterion(stats, settings)
    if not stop["passed"]:
        raise SamplerStopError(f"fold {fold.fold_id}, seed {seed}: 중단 기준을 채우지 못했다 {stop}. plan을 쓰지 않는다. "
                               "학습을 강행하지 말고 sampler와 라벨 support를 다시 검토한다")
    data = _npy_bytes(batches)
    meta = _make_meta(fi, settings, manifest, fold, seed, epochs, steps, batches.shape, sha256_bytes(data), stats, stop)
    return _plan(batches, fi, manifest, fold, seed, epochs, steps, meta, data, json_bytes(meta))


def load_batch_plan(plan_dir, cfg, manifest, fold, seed, epochs=None):
    """plan 파일을 읽고 검사한다. epochs가 None이면 sampler.plan_epochs와 같아야 한다.

    만든 곳과 다른 플랫폼(학습 인스턴스 등)에서도 읽을 수 있게 numpy 재직렬화 바이트나 float 끝자리에는 기대지 않는다.
      - 데이터: 파일 바이트의 sha256이 곁파일의 data.sha256과 같고, 읽은 배열의 dtype, shape, 값이 규칙에 맞는다.
      - 정확히 대조: manifest와 fold 파일 sha256, train clip 목록 sha256, epoch와 step 수, 모든 항목이 그 fold의
        train clip인지(아니면 LeakageError), batch 안 중복, 화자 x 감정 직사각형, 모든 anchor의 유효성, 중단 기준.
      - 곁파일: 데이터와 현재 설정에서 다시 계산한 내용(data.sha256은 읽은 파일 바이트의 값)과 값 단위로 대조한다.
        float만 허용 오차(META_FLOAT_TOL)를 두고 나머지 값과 키 집합, 목록 구조는 정확히 같아야 한다.
    어긋나면 BatchPlanError. 돌려주는 plan의 data_bytes와 meta_bytes는 읽은 파일 그대로다.
    """
    settings = sampler_settings(cfg)
    epochs, seed = _epochs(cfg, epochs), _seed(seed)
    data_name, meta_name = plan_file_names(fold.fold_id, seed)
    d = Path(plan_dir)
    meta_bytes, data_bytes = (d / meta_name).read_bytes(), (d / data_name).read_bytes()
    try:
        meta = json.loads(meta_bytes.decode("utf-8"))
    except ValueError as e:
        raise BatchPlanError(f"{meta_name}: JSON을 읽을 수 없다 ({e})") from e
    if not isinstance(meta, dict) or meta.get("format") != PLAN_FORMAT:
        raise BatchPlanError(f"{meta_name}: 형식이 {PLAN_FORMAT}가 아니다")
    if meta.get("fold_id") != fold.fold_id or meta.get("seed") != seed:
        raise BatchPlanError(f"{meta_name}: fold {meta.get('fold_id')}, seed {meta.get('seed')}가 요청한 "
                             f"fold {fold.fold_id}, seed {seed}와 다르다")
    data_meta = meta.get("data") if isinstance(meta.get("data"), dict) else {}
    data_sha256 = sha256_bytes(data_bytes)
    if data_sha256 != data_meta.get("sha256"):
        raise BatchPlanError(f"{data_name}: sha256이 곁파일의 값과 다르다")
    if meta.get("manifest_sha256") != manifest.sha256:
        raise BatchPlanError(f"{meta_name}: manifest sha256이 현재 manifest와 다르다")
    if meta.get("fold_file_sha256") != fold.sha256:
        raise BatchPlanError(f"{meta_name}: fold 파일 sha256이 현재 fold {fold.fold_id} 파일과 다르다")
    fi = _fold_index(manifest, fold)
    if meta.get("train_clip_list_sha256") != fi.train_clip_list_sha256:
        raise BatchPlanError(f"{meta_name}: train clip 목록 sha256이 fold {fold.fold_id}의 train clip과 다르다")
    steps = math.ceil(fi.train_rows.size / settings["target_batch_size"])
    if meta.get("epochs") != epochs or meta.get("steps_per_epoch") != steps:
        raise BatchPlanError(f"{meta_name}: epoch {meta.get('epochs')}, step {meta.get('steps_per_epoch')}가 "
                             f"기대값 {epochs}, {steps}와 다르다")
    try:
        arr = np.load(io.BytesIO(data_bytes), allow_pickle=False)
    except (ValueError, OSError, EOFError) as e:
        raise BatchPlanError(f"{data_name}: npy를 읽을 수 없다 ({e})") from e
    want_shape = (epochs, steps, settings["width"])
    if not isinstance(arr, np.ndarray) or arr.dtype != np.dtype(PLAN_DTYPE) or arr.shape != want_shape:
        got = (getattr(arr, "dtype", type(arr)), getattr(arr, "shape", None))
        raise BatchPlanError(f"{data_name}: 형식 {got}가 기대 {PLAN_DTYPE} {want_shape}와 다르다")
    stats = _summarize(arr, fi, settings, manifest, fold, cfg["labels"]["class_names"])
    if not stats["all_anchors_valid"]:
        raise BatchPlanError(f"{data_name}: positive나 negative가 없는 anchor가 있다")
    stop = _stop_criterion(stats, settings)
    if not stop["passed"]:
        raise SamplerStopError(f"{data_name}: 중단 기준을 채우지 못한다 {stop}")
    expect = _make_meta(fi, settings, manifest, fold, seed, epochs, steps, arr.shape, data_sha256, stats, stop)
    diffs = _diff_values(meta, expect)
    if diffs:
        raise BatchPlanError(f"{meta_name}: 곁파일이 데이터와 현재 설정에서 다시 계산한 내용과 다르다 "
                             f"(어긋난 곳 {len(diffs)}개: {diffs[:10]})")
    return _plan(arr, fi, manifest, fold, seed, epochs, steps, meta, data_bytes, meta_bytes)


# ---------- DataLoader ----------
class PlanBatchSampler(Sampler):
    """DataLoader(dataset, batch_sampler=...)에 넘긴다. plan의 epoch 하나를 Dataset index 목록으로 차례로 낸다.

    dataset은 plan과 같은 fold의 role train CremaLogMelDataset이고 clip 집합, label, 화자, manifest가 plan과 같아야 한다.
    어긋나면 BatchPlanError. epoch는 0부터이며 set_epoch로 바꾼다. A와 B가 같은 plan 파일을 읽으면 같은 순서를 낸다.
    """

    def __init__(self, plan, dataset, epoch):
        super().__init__()
        if getattr(dataset, "role", None) != "train":
            raise BatchPlanError(f"batch plan은 train Dataset에만 쓴다: role {getattr(dataset, 'role', None)}")
        if dataset.fold_id != plan.fold_id:
            raise BatchPlanError(f"Dataset의 fold {dataset.fold_id}가 plan의 fold {plan.fold_id}와 다르다")
        stats = getattr(dataset, "stats", None)  # 파형 Dataset(E3-W)은 정규화 통계 없이 manifest_sha256을 직접 갖는다
        if (stats.manifest_sha256 if stats is not None else dataset.manifest_sha256) != plan.manifest_sha256:
            raise BatchPlanError("Dataset과 plan의 manifest sha256이 다르다")
        ids = list(dataset.clip_ids)
        if len(set(ids)) != len(ids) or clip_list_sha256(ids) != plan.train_clip_list_sha256:
            raise BatchPlanError("Dataset의 clip 집합이 plan의 train clip 목록과 다르다")
        pos = {c: i for i, c in enumerate(ids)}
        index = np.full(len(plan.clip_ids), -1, dtype=np.int64)
        for r in plan.train_rows:
            i = pos[plan.clip_ids[r]]
            if dataset.labels[i] != plan.row_label[r] or dataset.speaker_ids[i] != int(plan.row_speaker[r]):
                raise BatchPlanError(f"{plan.clip_ids[r]}: Dataset의 label이나 화자가 plan의 manifest와 다르다")
            index[r] = i
        self.plan, self._index = plan, index
        self.set_epoch(epoch)

    def set_epoch(self, epoch):
        self.plan._check_epoch(epoch)
        self.epoch = int(epoch)

    def __iter__(self):
        for rows in self.plan.rows(self.epoch):
            idx = self._index[rows]
            if (idx < 0).any():
                raise BatchPlanError("plan에 Dataset 밖의 clip이 있다")
            yield idx.tolist()

    def __len__(self):
        return self.plan.steps_per_epoch


# ---------- val 진단용 고정 batch ----------
@dataclass(frozen=True)
class EvalBatches:
    """val 진단용 고정 batch. batches는 clip_id 목록의 목록, rows는 manifest 행 번호 [n_batches, width]."""
    fold_id: int
    seed: int
    role: str
    stream: str
    derived_seed: int
    n_speakers: int
    n_emotions: int
    batches: tuple
    sha256: str


def build_eval_batches(cfg, manifest, fold, seed, role, stream):
    """role(val) 화자의 clip으로 학습과 같은 규칙의 고정 batch를 한 epoch 분량 만든다. 만들 수 없으면 (None, 이유).

    구성은 sampler.n_speakers x n_emotions 하나뿐이다 (fallback 없음). 화자 선택 규칙과 폭은 sampler 설정 그대로다.
    난수는 random.Random(derive_seed(seed, "{stream}/fold_{fold_id}"))만 쓰고 전역 난수 상태를 바꾸지 않는다.
    """
    settings = dict(sampler_settings(cfg))
    target = [settings["n_speakers"], settings["n_emotions"]]
    settings.update(configs=[target], fallback=[], width=target[0] * target[1])
    ids = manifest.clips_of(fold.speakers(role))
    if not ids:
        return None, f"fold {fold.fold_id}: {role} clip이 없다"
    fi = _fold_index(manifest, fold)
    cells = make_cells(manifest, fold, ids, role=role)
    derived = derive_seed(_seed(seed), f"{stream}/fold_{fold.fold_id}")
    steps = math.ceil(len(ids) / settings["target_batch_size"])
    try:
        rows = _generate(cells, settings, random.Random(derived), 1, steps, fi.row_label, fi.row_speaker)[0]
    except RuntimeError as e:
        return None, f"fold {fold.fold_id}: {role} 화자로 {target[0]} x {target[1]} batch를 만들 수 없다 ({e})"
    batches = tuple(tuple(manifest.clip_ids[int(r)] for r in row if r != PAD) for row in rows)
    text = "".join("\n".join(b) + "\n\n" for b in batches)
    return EvalBatches(fold_id=fold.fold_id, seed=int(seed), role=role, stream=stream, derived_seed=derived,
                       n_speakers=target[0], n_emotions=target[1], batches=batches,
                       sha256=sha256_bytes(text.encode("utf-8"))), None


__all__ = ["BatchPlan", "BatchPlanError", "EvalBatches", "PAD", "PLAN_DTYPE", "PLAN_FORMAT", "PlanBatchSampler",
           "SamplerStopError", "build_batch_plan", "build_eval_batches", "check_batch", "choose_config",
           "feasible_configs", "load_batch_plan", "make_cells", "plan_file_names", "sampler_settings"]
