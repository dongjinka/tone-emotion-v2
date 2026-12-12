"""모델 A(soft CE)와 B(soft CE + lambda SAC)의 공통 학습 루프, 체크포인트, 실행 기록 (docs/design.md 4~7절, 9절).

이 Mac에서는 학습을 돌리지 않는다 (CPU smoke와 테스트만). 실제 학습은 vast.ai GPU에서 GPU마다 모델 하나씩 별도 프로세스로 한다.

A와 B는 이 파일의 같은 코드 경로로 학습한다. 다른 것은 손실(A는 soft CE, B는 soft CE + loss.lambda_sac * SAC)과 B의
projection head뿐이다. 입력 조건(P1 복제, P2 어댑터)은 설정의 input.channel_mode이고 A와 B가 같은 설정 파일을 쓴다.
  데이터  manifests/의 manifest, fold 파일, soft label, log-mel 캐시(데이터 sha256 확인), fold train 통계(norm_stats.json),
          batch plan만 읽는다. Dataset은 train과 val만 만든다. test 역할의 Dataset을 만들지 않고 test 화자의 clip을 읽지
          않는다. MELD, splits/, 원본 WAV를 열지 않는다. 통계는 다시 계산하지 않는다.
  입력    Dataset은 1채널 [1, 128, 451](정규화 뒤 오른쪽 0 채움)과 n_real을 낸다. 모델에는 x와 n_real만 넣는다
          (forward_features(x, n_real), 마스킹 풀링).
  batch   train은 batch plan 순서(PlanBatchSampler, epoch마다 set_epoch를 iter보다 먼저 부른다). plan 파일은
          sampler.plan_epochs(45) 분량이고 학습은 앞 training.epochs(20)개를 쓴다. A와 B가 같은 plan 파일을 읽는다.
          val은 순서대로 읽는다 (shuffle 없음, batch 크기 runtime.eval_batch_size).
  증강    SpecAugment (src/augment.py)를 장치로 옮기기 전의 CPU 학습 batch에 넣는다. 난수는 (seed, fold, epoch, step)의
          전용 Generator라 A와 B가 같은 마스크를 받고 전역 난수 상태를 건드리지 않는다. 마스크 sha256을 step마다 남긴다.
  손실    soft CE(q는 soft label)가 학습 CE다. VoiceVote 라벨의 hard CE는 기록만 한다. SAC는 VoiceVote 라벨로 계산한다.
  화자    Speaker ID는 B의 SAC와 진단에만 넘긴다. 모델에는 넣지 않는다. 예측은 classify(forward_features(x, n_real))의 argmax다.
  최적화  AdamW 파라미터 그룹 backbone(P2의 어댑터 포함, optimizer.lr_backbone), classifier(optimizer.lr_heads),
          projector(B만, optimizer.lr_heads). weight decay는 모든 파라미터에 optimizer.weight_decay. betas와 eps는 PyTorch
          기본값이며 실행 기록에 남긴다. 학습률 배율은 step 단위 LambdaLR이고 두 그룹에 같다 (lr_factor):
            s < W: (s + 1) / W,  W <= s < S: 0.5 * (1 + cos(pi * (s - W) / (S - W))),  W = scheduler.warmup_epochs x epoch당
            step 수, S = training.epochs x epoch당 step 수, s는 0부터 센 optimizer step. optimizer.step 뒤에 scheduler.step을
            한 번 부른다. gradient clipping, label smoothing, class weight, dropout, early stopping, EMA는 쓰지 않는다.
  정밀도  FP32만 쓴다 (training.precision float32). autocast와 GradScaler는 없다.
  멈춤    soft CE, SAC, total 가운데 하나라도 유한하지 않거나 gradient norm이 유한하지 않으면 값을 바꾸거나 건너뛰지 않고
          즉시 멈춘다. val hard CE나 soft CE가 유한하지 않아도 그 epoch를 기록하기 전에 멈춘다 (failure.json의 step은 null).
          멈추면 실행 폴더에 failure.json(epoch, step, 값)을 쓰고 run_meta의 세션 종료 상태를 failed로 남긴 뒤
          종료 코드 3으로 끝낸다. failure.json이 있는 실행 폴더는 resume하지 않는다.
          모델 B에서 projection head에 gradient가 하나도 없으면 RuntimeError로 멈춘다 (SAC가 backward에 들어가지 않았다).
  오류    설정, 인자, 기존 기록, 체크포인트가 규칙과 맞지 않거나 manifest, fold, soft label, 캐시, 통계, batch plan이 규칙과
          맞지 않으면 학습을 시작하지 않고 이유를 알린 뒤 종료 코드 2로 끝낸다. 실행 폴더를 만들기 전에 검사한다.
          사전학습 가중치를 쓰는데 파일이 torch hub 캐시에 없거나 sha256이 맞지 않을 때도 같다 (내려받지 않는다).
          그 밖의 예외는 그대로 올린다.
  평가    epoch마다 val 전체를 model.eval()과 torch.inference_mode()로 예측해 hard CE(VoiceVote), soft CE, Macro-F1 등을 낸다.
          best 체크포인트는 training.checkpoint_metric(val_macro_f1, VoiceVote 라벨)이 지금까지의 최고보다 엄격히 클 때만
          바꾼다 (동률이면 앞 epoch).
  진단    (design.md 7절, 기록 전용) B의 train step마다 SAC 포화 anchor 비율(anchor 손실 < ln|P(i)| +
          diagnostics.saturation_margin), positive와 negative 쌍의 평균 cosine을 내고 epoch로 합친다. val은 run마다 한 번
          만든 고정 batch(src.batch_sampler.build_eval_batches, val 화자 6명 x 감정 4개)로 eval 모드, 기울기 없이 같은 값과
          SAC를 낸다. 고정 batch를 만들 수 없는 fold면 null로 남기고 학습은 이어 간다. A는 projection head가 없어 비운다.
  결정성  random, numpy, torch의 seed와 DataLoader generator의 seed를 학습 seed와 "{runtime.seed_stream}/{용도}"에서 만든다
          (src.models.derive_seed). worker는 worker_init_fn으로 numpy와 random을 정한다. cudnn 설정은 runtime 절에서 읽는다.
          batch 순서와 SpecAugment 마스크가 (seed, fold, epoch, step)에서 정해지므로 CPU에서는 끊었다 이어 간 실행과 끊지
          않은 실행이 비트 단위로 같다.

epoch 번호는 1부터다 (epoch e는 plan의 epoch e - 1을 쓴다). 체크포인트의 epoch는 끝낸 epoch 수다.
학습 seed(--seed)는 설정의 training.seeds 가운데 하나여야 한다 (batch plan이 그 값으로 고정되어 있다).

입력 위치: manifest, fold, soft label, 캐시, 통계는 설정의 고정 경로(캐시는 환경변수 cache.dir_env도)에서 읽는다. 명령행으로는
바꿀 수 없다. 테스트만 run(..., sources=DataSources(...))나 main(argv, sources=...)로 합성 입력을 넣고, 그때는 run_meta의
data_sources에 그 경로가 남는다.

실행 폴더 <runs dir>/<run group>/fold{f}_seed{s}_{A 또는 B}/ (runs dir: --runs-dir, 없으면 환경변수 runs.dir_env, 없으면 runs.dir)
  config.yaml            쓴 설정 파일의 바이트 그대로 사본
  run_meta.json          실행 식별 정보와 해시, 패키지 버전, 결정성 설정, 세션(시작과 resume) 이력
  train_log.csv          epoch마다 한 행 (train_log_columns, 클래스별 val recall 열은 설정의 class_names에서)
  step_log.csv           step마다 한 행 (STEP_LOG_COLUMNS)
  val_metrics.jsonl      epoch마다 val 지표 전체 한 줄 (confusion matrix, soft CE, val 진단 포함)
  checkpoints/last.pt    epoch마다. resume용 (torch.load(weights_only=True)로 읽는다)
  checkpoints/best.pt    val 지표가 엄격히 좋아진 epoch의 추론용 상태와 그 epoch의 val 지표
  failure.json           멈췄을 때만
  smoke/                 --smoke-steps 실행의 기록 (체크포인트는 쓰지 않는다)
열 이름: ce는 학습 손실인 soft CE, hard_ce는 VoiceVote 라벨의 CE(기록만), val_ce는 val의 hard CE, val_soft_ce는 val의 soft CE다.
기록 파일은 epoch가 끝날 때마다 step_log, train_log, val_metrics, last.pt, best.pt 순서로 디스크에 반영한다.
체크포인트와 run_meta는 임시 파일에 쓴 뒤 os.replace로 바꾼다.
resume하면 last.pt의 epoch보다 뒤의 기록 행(끊긴 epoch의 것)과 끝 줄바꿈이 없는 마지막 줄(쓰다 끊긴 줄)을 지우고 이어 쓴다.
같은 epoch는 두 번 기록되지 않는다. last.pt를 쓴 뒤 best.pt를 쓰기 전에 끊겼으면 best.pt를 last.pt에서 다시 만든다.
첫 epoch의 last.pt를 쓰기 전에 끊긴 실행 폴더는 resume할 수 없다 (폴더를 지우고 처음부터 다시 실행한다).
peak VRAM은 epoch마다 torch.cuda.max_memory_allocated와 max_memory_reserved를 둘 다 남긴다 (CPU에서는 빈 값).

사용법 (저장소 루트에서)
  python -m src.train --fold 0 --seed 2026 --model A --config configs/v2_p1.yaml --device cuda:0 --run-group pilot_p1
  python -m src.train --fold 0 --seed 2026 --model A --config configs/v2_p1.yaml --device cuda:0 --run-group pilot_p1 --resume
"""
import argparse
import csv
import hashlib
import importlib.metadata
import io
import itertools
import json
import math
import os
import platform
import random
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import torch
import torch.nn.functional as F
import torchvision
import yaml
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader, default_collate
from torchvision.models import ResNet18_Weights

from src.audio_features import CacheMismatchError, LeakageError, LogMelCache, clip_list_sha256, load_norm_stats
from src.augment import augment_settings, spec_augment_
from src.batch_sampler import (BatchPlanError, PlanBatchSampler, SamplerStopError, build_eval_batches,
                               load_batch_plan)
from src.config import (DEFAULT_CONFIG, REPO, cache_dir, feature_config_hash, input_kind, json_bytes, repo_path,
                        set_cpu_threads, sha256_bytes, sha256_file, validate)
from src.dataset import CremaLogMelDataset, ManifestError, load_fold, load_manifest
from src.level_norm import level_settings
from src.losses import (sac_diagnostics, soft_cross_entropy, speaker_aware_contrastive_loss,
                        summarize_diagnostics)
from src.metrics import classification_metrics
from src.models import CHANNEL_MODES, build_model, derive_seed
from src.pretrained_hf import WeightsError
from src.soft_labels import SoftLabelError, load_soft_labels

CKPT_FORMAT = "tone_emotion_v2_train_checkpoint_v1"
RUN_META_FORMAT = "tone_emotion_v2_run_meta_v1"
COMMIT_ENV = "TONE_EMOTION_COMMIT"
NORM_STATS_FILE = "norm_stats.json"
PRETRAINED_WEIGHTS = ResNet18_Weights.IMAGENET1K_V1

CONFIG_COPY, RUN_META, TRAIN_LOG, STEP_LOG, VAL_LOG = (
    "config.yaml", "run_meta.json", "train_log.csv", "step_log.csv", "val_metrics.jsonl")
FAILURE, CKPT_DIR, LAST, BEST, SMOKE_DIR = "failure.json", "checkpoints", "last.pt", "best.pt", "smoke"

SUPPORTED_CHECKPOINT_METRIC = "val_macro_f1"
SUPPORTED_SPEAKER_ORDER = "reuse_aware"  # 고정 plan을 만든 화자 선택 규칙
SUPPORTED_SCHEDULER = "warmup_cosine"
EXIT_OK, EXIT_RUN_ERROR, EXIT_NONFINITE = 0, 2, 3
GROUP_NAMES = ("backbone", "classifier", "projector")

TRAIN_LOG_HEAD = (
    "epoch", "steps", "samples_seen", "train_ce_mean", "train_hard_ce_mean", "train_sac_mean", "train_total_mean",
    "lambda_sac_over_ce", "train_sac_saturated_fraction", "train_pos_cos_mean", "train_neg_cos_mean",
    "lr_backbone", "lr_classifier", "lr_projector",
    "grad_norm_total_mean", "grad_norm_total_max", "grad_norm_backbone_mean", "grad_norm_backbone_max",
    "grad_norm_classifier_mean", "grad_norm_classifier_max", "grad_norm_projector_mean", "grad_norm_projector_max",
    "valid_anchor_fraction_mean", "valid_anchor_fraction_min", "mean_positive_count", "mean_negative_count",
    "train_accuracy", "val_ce", "val_soft_ce", "val_accuracy", "val_macro_f1", "val_uar",
    "val_diag_sac_mean", "val_diag_saturated_fraction", "val_diag_pos_cos_mean", "val_diag_neg_cos_mean")
TRAIN_LOG_TAIL = ("train_seconds", "val_seconds", "epoch_seconds", "peak_vram_mb", "peak_vram_reserved_mb", "is_best")
STEP_LOG_COLUMNS = ("epoch", "step", "batch_size", "ce", "hard_ce", "sac", "total", "lr_scale", "grad_norm_total",
                    "valid_anchor_fraction", "mean_positive_count", "mean_negative_count", "sac_saturated_fraction",
                    "pos_cos_mean", "neg_cos_mean", "step_seconds", "batch_clips_sha256", "specaug_sha256")
# 같은 조건으로 다시 실행해도 값이 달라지는 열 (시간과 VRAM). 끊었다 이어 간 실행과 비교할 때 뺀다.
TIME_COLUMNS = frozenset({"train_seconds", "val_seconds", "epoch_seconds", "step_seconds", "peak_vram_mb",
                          "peak_vram_reserved_mb"})
# 학습을 시작하기 전에 입력 데이터가 규칙과 맞지 않을 때 기존 모듈이 내는 예외. RunError(종료 코드 2)로 바꾼다.
DATA_ERRORS = (BatchPlanError, SamplerStopError, CacheMismatchError, ManifestError, LeakageError, SoftLabelError,
               FileNotFoundError)

# check_pair가 같은 종료 상태로 보는 것. 이미 끝난 실행을 resume하면 nothing_to_do가 되므로 completed와 같다.
END_STATUS_SAME = {"nothing_to_do": "completed"}
# A와 B 실행이 같아야 하는 식별 정보 (check_pair). model_type만 다르다.
IDENTITY_KEYS = ("fold_id", "seed", "model_type", "config_sha256", "feature_config_sha256", "manifest_sha256",
                 "fold_file_sha256", "train_clip_list_sha256", "val_clip_list_sha256", "cache_data_sha256",
                 "norm_mean", "norm_std", "norm_stats_clip_list_sha256", "soft_labels_sha256", "plan_data_sha256",
                 "plan_meta_sha256", "batch_plan_seed", "val_diag_batches_sha256", "pretrained",
                 "pretrained_weights_sha256", "device_type")
BEST_KEYS = ("format", "fold_id", "seed", "model_type", "epoch", "model_state", "best_val_metric", "best_epoch",
             "checkpoint_metric", "batch_plan_seed", "config", "class_mapping", "identity", "code_commit",
             "val_metrics", "global_step")


class RunError(RuntimeError):
    """설정, 인자, 기존 기록, 체크포인트가 규칙과 맞지 않아 학습을 시작하거나 이어 가지 않는다 (종료 코드 2)."""


class NonFiniteError(RuntimeError):
    """loss나 gradient norm이 유한하지 않아 멈췄다 (종료 코드 3)."""

    def __init__(self, epoch, step, where, values, rows, message=None):
        super().__init__(message or f"epoch {epoch}, step {step}: {where}가 유한하지 않다 {values}")
        self.epoch, self.step, self.where, self.values, self.rows = epoch, step, where, values, rows


# ---------- 설정과 인자 ----------
def read_config(path):
    """설정 파일 바이트를 한 번 읽어 (dict, 바이트). config.yaml 사본과 sha256은 이 바이트로 만든다."""
    raw = Path(path).read_bytes()
    cfg = yaml.safe_load(raw.decode("utf-8"))
    validate(cfg)
    return cfg, raw


def _is_int(v, lo):
    return isinstance(v, int) and not isinstance(v, bool) and v >= lo


def _is_pos_real(v, allow_zero=False):
    return (isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
            and (v >= 0 if allow_zero else v > 0))


def _augment_ok(cfg):
    if input_kind(cfg) == "waveform":  # E3-W: log-mel SpecAugment 없음. 시간 마스킹은 모델이 한다 (design.md 14.3절)
        return cfg.get("augment") == {"name": "none"}
    try:
        augment_settings(cfg.get("augment") or {})
        return True
    except (ValueError, KeyError, TypeError):
        return False


def _level_ok(cfg):
    try:
        level_settings(cfg)
        return True
    except (ValueError, KeyError, TypeError):
        return False


def _level_none(cfg):
    return ((cfg.get("normalization") or {}).get("level", "none")) == "none"


def _ast_checks(cfg):
    """input.kind ast_fbank(E3-T)의 입력과 모델 항목 (src.models_ast.train_config_checks)."""
    from src.models_ast import train_config_checks
    return train_config_checks(cfg)


def _waveform_ok(cfg):
    """input.kind waveform(E3-W)이면 백본 wavlm_base_plus, input.pad_value 0, RAVDESS 캐시 위치, CNN 고정, 시간 마스크
    stream, 고정 HF 설정 값이 있다. 백본 wavlm_base_plus는 waveform 입력만 받는다."""
    inp, md = cfg.get("input") or {}, cfg["model"]
    if input_kind(cfg) != "waveform":
        return md.get("backbone") != "wavlm_base_plus"
    return (md.get("backbone") == "wavlm_base_plus" and inp.get("pad_value") == 0.0
            and all(isinstance(inp.get(k), str) and inp[k] for k in ("ravdess_cache_dir", "ravdess_cache_dir_env"))
            and md.get("freeze_feature_encoder") is True and isinstance(md.get("hf_config_expect"), dict)
            and _is_int(md.get("feature_dim"), 1))


def check_train_config(cfg):
    """학습 루프가 지원하는 설정인지. 어기면 RunError (설정이 실제 동작과 다른 말을 하지 않게)."""
    lo, op, sc, tr, rt, rn = cfg["loss"], cfg["optimizer"], cfg["scheduler"], cfg["training"], cfg["runtime"], cfg["runs"]
    md, sp, dg = cfg["model"], cfg["sampler"], cfg.get("diagnostics") or {}
    inp = cfg.get("input") or {}
    kind = input_kind(cfg)
    wave = kind == "waveform"  # E3-W (design.md 14.3절): channel_mode, pool_time_stride, SpecAugment 없음
    ast = kind == "ast_fbank"  # E3-T (design.md 14.4절): channel_mode, masked_mean 풀링 없음. SpecAugment는 v2 값
    streams = [md.get("projection_init_stream"), rt.get("seed_stream"),
               md.get("time_mask_stream") if wave else (cfg.get("augment") or {}).get("rng_stream"),
               dg.get("val_batches_stream"), sp.get("rng_stream")]
    checks = [
        ("input.kind는 logmel, waveform, ast_fbank 가운데 하나", kind in ("logmel", "waveform", "ast_fbank")),
        ("input.kind waveform과 백본 wavlm_base_plus는 함께 쓰고 그 값이 규칙에 맞다", _waveform_ok(cfg)),
        ("input.kind ast_fbank와 백본 ast_audioset은 함께 쓴다", ast == (md.get("backbone") == "ast_audioset")),
        (f"input.channel_mode는 {CHANNEL_MODES} 가운데 하나", wave or ast or inp.get("channel_mode") in CHANNEL_MODES),
        ("model.pooling은 masked_mean, pool_time_stride는 1 이상의 정수 (ast_fbank 입력은 아래 AST 항목)",
         ast or (md.get("pooling") == "masked_mean" and (wave or _is_int(md.get("pool_time_stride"), 1)))),
        *(_ast_checks(cfg) if ast else []),
        ("loss.target은 soft (A와 B 모두 soft target CE)", lo.get("target") == "soft"),
        ("loss.sac_labels는 voice_vote (SAC의 감정은 VoiceVote 다수결)", lo.get("sac_labels") == "voice_vote"),
        ("loss.sac_float32는 true (SAC 구현은 float32 계산만 지원한다)", lo.get("sac_float32") is True),
        ("loss.lambda_sac는 0보다 큰 유한한 값", _is_pos_real(lo.get("lambda_sac"))),
        ("loss.temperature는 0보다 큰 유한한 값", _is_pos_real(lo.get("temperature"))),
        ("augment는 specaugment이고 값이 규칙에 맞다 (src.augment.augment_settings. waveform 입력은 {name: none})",
         _augment_ok(cfg)),
        ("normalization.level은 none(기본) 또는 utterance_mean이고 utterance_mean이면 level_floor_atol이 0 이상 "
         "(src.level_norm.level_settings)", _level_ok(cfg)),
        ("normalization.level utterance_mean은 input.kind logmel에서만 쓴다", kind == "logmel" or _level_none(cfg)),
        ("optimizer.name은 AdamW", op.get("name") == "AdamW"),
        ("optimizer.lr_backbone, lr_heads는 0보다 큰 값",
         _is_pos_real(op.get("lr_backbone")) and _is_pos_real(op.get("lr_heads"))),
        ("optimizer.weight_decay는 0 이상", _is_pos_real(op.get("weight_decay"), allow_zero=True)),
        (f"scheduler.name은 {SUPPORTED_SCHEDULER}", sc.get("name") == SUPPORTED_SCHEDULER),
        ("training.epochs는 1 이상의 정수", _is_int(tr.get("epochs"), 1)),
        ("scheduler.warmup_epochs는 0 이상 training.epochs 미만의 정수",
         _is_int(sc.get("warmup_epochs"), 0) and _is_int(tr.get("epochs"), 1) and sc["warmup_epochs"] < tr["epochs"]),
        ("sampler.plan_epochs는 training.epochs 이상의 정수 (고정 plan의 앞 training.epochs개를 쓴다)",
         _is_int(sp.get("plan_epochs"), 1) and _is_int(tr.get("epochs"), 1) and sp["plan_epochs"] >= tr["epochs"]),
        (f"sampler.speaker_order는 {SUPPORTED_SPEAKER_ORDER} (고정 plan을 만든 규칙)",
         sp.get("speaker_order") == SUPPORTED_SPEAKER_ORDER),
        ("training.early_stopping은 false (구현하지 않는다)", tr.get("early_stopping") is False),
        (f"training.checkpoint_metric은 {SUPPORTED_CHECKPOINT_METRIC}",
         tr.get("checkpoint_metric") == SUPPORTED_CHECKPOINT_METRIC),
        ("training.precision은 float32 (AMP를 쓰지 않는다)", tr.get("precision") == "float32"),
        ("training.seeds는 0 이상의 정수가 중복 없이 하나 이상 있는 목록",
         isinstance(tr.get("seeds"), list) and bool(tr["seeds"]) and all(_is_int(s, 0) for s in tr["seeds"])
         and len(set(tr["seeds"])) == len(tr["seeds"])),
        ("diagnostics.saturation_margin은 0 이상의 유한한 값", _is_pos_real(dg.get("saturation_margin"), allow_zero=True)),
        ("runtime.eval_batch_size는 1 이상의 정수", _is_int(rt.get("eval_batch_size"), 1)),
        ("runtime.num_workers는 0 이상의 정수", _is_int(rt.get("num_workers"), 0)),
        ("runtime.torch_threads는 1 이상의 정수", _is_int(rt.get("torch_threads"), 1)),
        ("runtime.cudnn_deterministic, cudnn_benchmark는 bool",
         isinstance(rt.get("cudnn_deterministic"), bool) and isinstance(rt.get("cudnn_benchmark"), bool)),
        ("runs.dir, runs.dir_env는 비지 않은 문자열",
         all(isinstance(rn.get(k), str) and rn.get(k) for k in ("dir", "dir_env"))),
        ("난수 stream 이름(model.projection_init_stream, runtime.seed_stream, augment.rng_stream 또는 waveform 입력의 "
         "model.time_mask_stream, diagnostics.val_batches_stream, sampler.rng_stream)은 비지 않은 문자열이고 서로 다르다",
         all(isinstance(s, str) and s for s in streams) and len(set(streams)) == len(streams)),
    ]
    bad = [name for name, ok in checks if not ok]
    if bad:
        raise RunError(f"학습 루프가 지원하지 않는 설정이다: {bad}")


def build_parser():
    ap = argparse.ArgumentParser(prog="python -m src.train", description="모델 A(soft CE), B(soft CE + SAC) 학습")
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--seed", type=int, required=True, help="학습 seed (기본값 없음)")
    ap.add_argument("--model", choices=("A", "B"), required=True)
    ap.add_argument("--run-group", required=True, help="실행 폴더 <runs dir>/<run group>/fold{f}_seed{s}_{model}/")
    ap.add_argument("--device", default="cuda:0", help="cuda:N 또는 cpu (cpu는 smoke와 테스트용)")
    ap.add_argument("--stop-after-epoch", type=int, default=None,
                    help="N번째 epoch까지 끝내고 정상 종료한다. epoch 수, 학습률 일정, batch plan은 설정 그대로다")
    ap.add_argument("--resume", action="store_true", help="실행 폴더의 checkpoints/last.pt에서 이어 간다")
    ap.add_argument("--allow-commit-change", action="store_true",
                    help="--resume에서 체크포인트와 코드 커밋이 달라도 이어 간다. 두 커밋을 모두 기록한다")
    ap.add_argument("--smoke-steps", type=int, default=None,
                    help="첫 epoch의 N step과 val batch 하나만. 체크포인트를 쓰지 않고 기록은 smoke/에 둔다")
    ap.add_argument("--num-workers", type=int, default=None, help="DataLoader worker 수 (기본: runtime.num_workers)")
    ap.add_argument("--plans-dir", type=Path, default=None, help="batch plan 위치 (기본: sampler.batch_plans_dir)")
    ap.add_argument("--runs-dir", type=Path, default=None, help="실행 기록 위치 (기본: 환경변수 runs.dir_env, runs.dir)")
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    ap.add_argument("--no-pretrained", action="store_true", help="smoke와 테스트 전용. 실행 기록에 pretrained false로 남는다")
    ap.add_argument("--record", action="append", default=[], metavar="KEY=VALUE",
                    help="실행 기록의 external 항목에 그대로 남긴다 (컨테이너 이미지 등). 여러 번 쓸 수 있다")
    return ap


def parse_records(items):
    out = {}
    for it in items:
        key, sep, value = it.partition("=")
        if not sep or not key.strip():
            raise RunError(f"--record는 KEY=VALUE 형식이다: {it!r}")
        if key in out:
            raise RunError(f"--record 키가 중복된다: {key}")
        out[key] = value
    return out


def check_args(args, cfg):
    problems = []
    if not 0 <= args.fold < cfg["data"]["n_folds"]:
        problems.append(f"--fold는 0~{cfg['data']['n_folds'] - 1}")
    if args.seed not in cfg["training"]["seeds"]:
        problems.append(f"--seed는 설정의 training.seeds {cfg['training']['seeds']} 가운데 하나 (받은 값 {args.seed})")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", args.run_group) or ".." in args.run_group:
        problems.append("--run-group은 영문자, 숫자, '.', '_', '-'만 쓴다 (경로 구분자 없음)")
    epochs = cfg["training"]["epochs"]
    if args.stop_after_epoch is not None and not 1 <= args.stop_after_epoch <= epochs:
        problems.append(f"--stop-after-epoch는 1~{epochs}")
    if args.smoke_steps is not None:
        if args.smoke_steps < 1:
            problems.append("--smoke-steps는 1 이상")
        if args.resume or args.stop_after_epoch is not None or args.allow_commit_change:
            problems.append("--smoke-steps는 --resume, --stop-after-epoch, --allow-commit-change와 함께 쓰지 않는다")
    if args.allow_commit_change and not args.resume:
        problems.append("--allow-commit-change는 --resume과 함께만 쓴다")
    if args.num_workers is not None and args.num_workers < 0:
        problems.append("--num-workers는 0 이상")
    e1_models = (cfg.get("e1") or {}).get("models")
    if e1_models is not None and getattr(args, "model", None) is not None and args.model not in e1_models:
        problems.append(f"--model은 설정의 e1.models {e1_models} 가운데 하나 (받은 값 {args.model}. docs/design.md 13.1)")
    if problems:
        raise RunError(f"명령행 인자가 규칙에 맞지 않는다: {problems}")


def resolve_device(name):
    """cpu 또는 cuda:N. MPS는 쓰지 않는다."""
    if name == "cpu":
        return torch.device("cpu")
    m = re.fullmatch(r"cuda:(\d+)", name)
    if not m:
        raise RunError(f"--device는 cpu 또는 cuda:N이다: {name}")
    if not torch.cuda.is_available() or int(m.group(1)) >= torch.cuda.device_count():
        raise RunError(f"{name}를 쓸 수 없다 (CUDA 장치 {torch.cuda.device_count() if torch.cuda.is_available() else 0}개)")
    return torch.device(name)


def resolve_runs_dir(cfg, cli=None):
    """실행 기록 위치. --runs-dir, 환경변수(runs.dir_env, 기본 RUNS_DIR), 저장소 기준 runs.dir 순서."""
    if cli is not None:
        return Path(cli).resolve()
    env = os.environ.get(cfg["runs"]["dir_env"])
    return Path(env).resolve() if env else repo_path(cfg["runs"]["dir"]).resolve()


def run_name(fold_id, seed, model_type):
    return f"fold{fold_id}_seed{seed}_{model_type}"


# ---------- 코드 커밋, 환경 ----------
def _git(*args):
    try:
        r = subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, text=True, timeout=120)
    except (OSError, subprocess.SubprocessError):
        return None
    return r.stdout if r.returncode == 0 else None


def git_commit_info(exclude=()):
    """git rev-parse HEAD와 git status --porcelain. 저장소(REPO)가 git 작업 트리가 아니거나 git이 없으면 None.

    exclude는 status에서 뺄 저장소 기준 경로(실행 기록 위치가 저장소 안일 때)다. 경로는 glob으로 풀지 않고 글자 그대로
    뺀다 (literal. glob이면 runs* 같은 이름이 다른 파일까지 뺀다). 추적하지 않는 파일은 폴더로 묶지 않고 하나씩 본다
    (-uall. status_lines가 파일 단위로 남는다).
    """
    top = _git("rev-parse", "--show-toplevel")
    if top is None or Path(top.strip()).resolve() != REPO.resolve():
        return None
    head = _git("rev-parse", "HEAD")
    status = _git("status", "--porcelain", "--untracked-files=all", "--", ".",
                  *(f":(exclude,literal){p}" for p in exclude))
    if head is None or status is None:
        return None
    lines = [ln for ln in status.splitlines() if ln.strip()]
    return {"commit": head.strip(), "source": "git", "dirty": bool(lines), "status_lines": lines[:200],
            "n_status_lines": len(lines)}


def resolve_commit(device, smoke, runs_dir):
    """코드 커밋. git이 없거나 저장소가 아니면 환경변수 TONE_EMOTION_COMMIT, 그것도 없으면 RunError.

    --smoke-steps이거나 device가 cpu면 "unknown"을 허용한다.
    """
    exclude = []
    try:
        rel = Path(runs_dir).resolve().relative_to(REPO.resolve()).as_posix()
        if rel != ".":  # 저장소 루트 전체를 빼면 모든 변경이 안 보이므로 빼지 않는다
            exclude.append(rel)
    except ValueError:
        pass
    info = git_commit_info(exclude)
    if info is not None:
        return info
    env = os.environ.get(COMMIT_ENV, "").strip()
    if env:
        return {"commit": env, "source": "env", "dirty": None, "status_lines": None, "n_status_lines": None}
    if smoke or device.type == "cpu":
        return {"commit": "unknown", "source": "unknown", "dirty": None, "status_lines": None, "n_status_lines": None}
    raise RunError(f"코드 커밋을 알 수 없다. git 저장소에서 실행하거나 환경변수 {COMMIT_ENV}에 커밋 해시를 넣는다")


# 실행 기록에 남기고 대조하는 패키지 (check_pair, scripts/run_final_cv.py). LATE_PACKAGE_KEYS는 E3(2026-12-13)부터 기록한다.
# 그 전 기록(v2, E1)에는 키가 없으므로 대조하는 기록 가운데 하나라도 키가 있을 때만 본다 (compared_package_keys)
PACKAGE_KEYS = ("python", "torch", "torchvision", "numpy", "cuda", "cudnn", "transformers", "safetensors")
LATE_PACKAGE_KEYS = ("transformers", "safetensors")


def _dist_version(name):
    """설치된 배포판 버전 (import하지 않는다). 없으면 None."""
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


# 이 모듈을 import할 때 한 번 읽는다 (학습 도중에는 패키지 메타 파일을 열지 않는다. 프로세스 안에서 버전은 바뀌지 않는다)
_LATE_VERSIONS = {k: _dist_version(k) for k in LATE_PACKAGE_KEYS}


def package_info():
    try:
        cudnn = torch.backends.cudnn.version()
    except Exception:  # noqa: BLE001  cuDNN이 없는 빌드
        cudnn = None
    return {"python": platform.python_version(), "torch": torch.__version__, "torchvision": torchvision.__version__,
            "numpy": np.__version__, "cuda": torch.version.cuda, "cudnn": cudnn,
            **_LATE_VERSIONS,
            "platform": platform.platform()}


def compared_package_keys(records):
    """대조할 패키지 키. records: 기록된 packages dict 목록. LATE_PACKAGE_KEYS는 그 가운데 하나라도 키가 있을 때만 넣는다
    (키가 없는 이전 기록끼리나 그 기록과 지금 환경을 대조할 때 빼서 v2와 E1 기록의 대조 결과가 바뀌지 않게 한다. 키가 있는
    기록과 없는 기록이 섞이면 넣는다: 값이 달라 어긋남으로 센다)."""
    return tuple(k for k in PACKAGE_KEYS
                 if k not in LATE_PACKAGE_KEYS or any(k in (r or {}) for r in records))


def device_info(device):
    if device.type == "cuda":
        p = torch.cuda.get_device_properties(device)
        return {"type": "cuda", "index": device.index, "name": p.name, "total_memory_mb": p.total_memory / 2 ** 20}
    return {"type": "cpu", "index": None, "name": platform.processor() or platform.machine()}


def pretrained_weights_record():
    """torch hub 캐시의 사전학습 가중치 파일 sha256. 파일 이름에 든 접두어로 시작하지 않거나 파일이 없으면 RunError."""
    name = Path(urlparse(PRETRAINED_WEIGHTS.url).path).name
    m = re.search(r"-([0-9a-f]{6,})\.[A-Za-z0-9]+$", name)
    if not m:
        raise RunError(f"가중치 파일 이름 {name}에 sha256 접두어가 없다")
    path = Path(torch.hub.get_dir()) / "checkpoints" / name
    if not path.is_file():
        raise RunError(f"사전학습 가중치 파일이 없다: {path}")
    digest = sha256_file(path)
    if not digest.startswith(m.group(1)):
        raise RunError(f"{name}의 sha256 {digest}가 파일 이름의 접두어 {m.group(1)}로 시작하지 않는다")
    return {"file": name, "url": PRETRAINED_WEIGHTS.url, "sha256": digest, "prefix": m.group(1)}


def backbone_weights_record(cfg):
    """사전학습 가중치 기록. resnet18은 torch hub 캐시(pretrained_weights_record), wavlm_base_plus와 ast_audioset은 고정
    파일 대조 (src.models_wavlm.weights_record, E3-W. src.models_ast.weights_record, E3-T). 파일이 없거나 다르면 RunError."""
    backbone = cfg["model"]["backbone"]
    if backbone == "wavlm_base_plus":
        from src.models_wavlm import weights_record
    elif backbone == "ast_audioset":
        from src.models_ast import weights_record
    else:
        return pretrained_weights_record()
    try:
        return weights_record()
    except WeightsError as e:
        name = "WavLM" if backbone == "wavlm_base_plus" else "AST"
        raise RunError(f"{name} 사전학습 가중치를 확인하지 못했다: {e}") from e


# ---------- 결정성 ----------
def set_determinism(cfg):
    rt = cfg["runtime"]
    torch.backends.cudnn.deterministic = rt["cudnn_deterministic"]
    torch.backends.cudnn.benchmark = rt["cudnn_benchmark"]
    return {"cudnn_deterministic": torch.backends.cudnn.deterministic,
            "cudnn_benchmark": torch.backends.cudnn.benchmark, "torch_threads": torch.get_num_threads()}


def seed_everything(seed, stream):
    seeds = {"random": derive_seed(seed, f"{stream}/random"),
             "numpy": derive_seed(seed, f"{stream}/numpy") % (2 ** 32),
             "torch": derive_seed(seed, f"{stream}/torch")}
    random.seed(seeds["random"])
    np.random.seed(seeds["numpy"])
    torch.manual_seed(seeds["torch"])
    return seeds


def loader_seed(seed, stream, role, epoch):
    """DataLoader generator의 epoch별 seed. resume해도 같은 값이 나오게 epoch에서 다시 만든다."""
    return derive_seed(seed, f"{stream}/{role}_loader/epoch_{epoch}")


def _seed_worker(worker_id):
    s = torch.initial_seed() % (2 ** 32)
    np.random.seed(s)
    random.seed(s)


def rng_state(device):
    v, st, gauss = random.getstate()
    name, keys, pos, has_gauss, cached = np.random.get_state()
    out = {"python": {"version": v, "state": list(st), "gauss_next": gauss},
           "numpy": {"name": name, "keys": [int(k) for k in keys], "pos": int(pos), "has_gauss": int(has_gauss),
                     "cached_gaussian": float(cached)},
           "torch_cpu": torch.get_rng_state()}
    if device.type == "cuda":
        out["torch_cuda"] = torch.cuda.get_rng_state(device)
    return out


def restore_rng_state(st, device):
    random.setstate((st["python"]["version"], tuple(st["python"]["state"]), st["python"]["gauss_next"]))
    n = st["numpy"]
    np.random.set_state((n["name"], np.array(n["keys"], dtype=np.uint32), n["pos"], n["has_gauss"],
                         n["cached_gaussian"]))
    torch.set_rng_state(st["torch_cpu"])
    if device.type == "cuda" and "torch_cuda" in st:
        torch.cuda.set_rng_state(st["torch_cuda"], device)


# ---------- 데이터 ----------
@dataclass(frozen=True)
class DataSources:
    """Data가 읽는 입력 위치를 바꾼다. 테스트 전용이고 명령행으로는 노출하지 않는다 (실행에서 다른 manifest, fold, 통계,
    soft label을 읽을 길을 만들지 않는다). None인 항목은 설정의 고정 경로를 쓴다. verify_meta가 False면 manifest, fold
    파일을 manifest_meta.json과, soft label을 soft_labels_meta.json과 대조하지 않는다 (합성 데이터는 그 목록에 없다)."""
    manifest_path: Path = None
    folds_dir: Path = None
    cache_dir: Path = None
    stats_path: Path = None
    soft_labels_path: Path = None
    verify_meta: bool = True

    def record(self):
        return {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(self).items()}


def _load(what, fn, *a, also=()):
    """입력 하나를 읽는다. 규칙과 맞지 않아 기존 모듈이 내는 예외(DATA_ERRORS와 also)는 RunError로 바꾼다."""
    try:
        return fn(*a)
    except (*DATA_ERRORS, *also) as e:
        raise RunError(f"{what}가 규칙과 맞지 않아 학습을 시작하지 않는다. {type(e).__name__}: {e}") from e


class Data:
    """fold 하나의 train과 val, val 진단용 고정 batch. test 역할의 Dataset은 만들지 않는다.

    읽는 순서는 manifest, fold, soft label, batch plan, 캐시, 통계, Dataset이다 (가벼운 검사부터 해서 일찍 멈춘다).
    """

    def __init__(self, cfg, fold_id, seed, plans_dir, device, num_workers, sources=None, partial_cache_ok=False):
        src = sources or DataSources()
        self.sources = sources
        self.manifest = _load("manifest", load_manifest, cfg, src.manifest_path, src.verify_meta)
        self.fold = _load(f"fold {fold_id} 파일", load_fold, cfg, fold_id, self.manifest, src.folds_dir,
                          src.verify_meta)
        self.soft = _load("soft label", load_soft_labels, cfg, self.manifest, src.soft_labels_path, None,
                          src.verify_meta)
        self.plans_dir = Path(plans_dir)
        self.plan = _load(f"batch plan ({self.plans_dir})", load_batch_plan, self.plans_dir, cfg, self.manifest,
                          self.fold, seed, also=(ValueError,))
        if cfg["training"]["epochs"] > self.plan.epochs:
            raise RunError(f"batch plan의 epoch {self.plan.epochs}개가 training.epochs {cfg['training']['epochs']}보다 적다")
        cdir = Path(src.cache_dir) if src.cache_dir is not None else cache_dir(cfg)
        kind = input_kind(cfg)
        if kind == "waveform":  # E3-W: 파형 캐시, 정규화 통계 없음. 시험용 캐시는 smoke에서만 받는다
            from src.input_waveform import CremaWaveDataset, WaveCache
            self.cache = _load(f"파형 캐시 ({cdir})", WaveCache, cdir, cfg, self.manifest.sha256, True)
            self.stats_path = self.stats_file_sha256 = self.stats = None
            self.train_ds = _load("train Dataset", CremaWaveDataset, cfg, self.fold, "train", self.manifest, self.cache,
                                  None, self.soft, partial_cache_ok, also=(ValueError,))
            self.val_ds = _load("val Dataset", CremaWaveDataset, cfg, self.fold, "val", self.manifest, self.cache,
                                None, self.soft, partial_cache_ok, also=(ValueError,))
        elif kind == "ast_fbank":  # E3-T: AST fbank 캐시, fold 통계 대신 AudioSet 고정 정규화 (src/input_ast.py)
            from src import input_ast as IA
            self.cache = _load(f"AST fbank 캐시 ({cdir})", IA.AstFbankCache, cdir, cfg, self.manifest.sha256, True)
            if self.cache.partial and not partial_cache_ok:
                # 캐시 일부를 드러내는 fold 통계가 없으므로 시험용 캐시(selection.partial)는 여기서 막는다 (smoke만)
                raise RunError(f"{cdir}는 시험용 부분 캐시(selection.partial)다. smoke에만 쓴다")
            self.stats_path, self.stats_file_sha256 = None, None
            self.stats = _load("AST 고정 정규화", IA.fixed_norm, cfg, fold_id, self.cache)
            self.train_ds = _load("train Dataset", IA.CremaAstDataset, cfg, self.fold, "train", self.manifest,
                                  self.cache, self.stats, None, False, self.soft, also=(ValueError,))
            self.val_ds = _load("val Dataset", IA.CremaAstDataset, cfg, self.fold, "val", self.manifest, self.cache,
                                self.stats, None, False, self.soft, also=(ValueError,))
        else:
            self.cache = _load(f"log-mel 캐시 ({cdir})", LogMelCache, cdir, cfg, self.manifest.sha256, True)
            self.stats_path = Path(src.stats_path) if src.stats_path is not None \
                else repo_path(cfg["cache"]["stage1_dir"]) / NORM_STATS_FILE
            self.stats_file_sha256 = _load(f"정규화 통계 ({self.stats_path})", sha256_file, self.stats_path)
            self.stats = _load(f"정규화 통계 ({self.stats_path})", load_norm_stats, self.stats_path, fold_id,
                               also=(KeyError,))
            self.train_ds = _load("train Dataset", CremaLogMelDataset, cfg, self.fold, "train", self.manifest,
                                  self.cache, self.stats, None, False, self.soft, also=(ValueError,))
            self.val_ds = _load("val Dataset", CremaLogMelDataset, cfg, self.fold, "val", self.manifest, self.cache,
                                self.stats, None, False, self.soft, also=(ValueError,))
        self.train_clip_list_sha256 = clip_list_sha256(self.train_ds.clip_ids)
        self.val_clip_list_sha256 = clip_list_sha256(self.val_ds.clip_ids)
        held = self.manifest.held_out & (set(self.train_ds.clip_ids) | set(self.val_ds.clip_ids))
        if held:  # E1 평가 문장 clip은 학습과 선택에 들어가지 않는다 (Manifest.clips_of가 이미 뺀다. 여기서 한 번 더 본다)
            raise RunError(f"E1 평가 문장 clip {len(held)}개가 train이나 val Dataset에 있다. 학습을 시작하지 않는다")
        # 파형(E3-W)은 통계가 없고 AST(E3-T)는 clip 목록이 없는 고정 상수다
        if kind == "logmel" and self.stats.clip_list_sha256 != self.train_clip_list_sha256:
            raise RunError(f"fold {fold_id} 통계의 clip 목록 sha256이 이 fold의 train clip 목록과 다르다")
        self.sampler = _load("batch plan과 train Dataset", PlanBatchSampler, self.plan, self.train_ds, 0)
        # val 진단용 고정 batch (design.md 7절). 만들 수 없으면 None과 이유를 남기고 학습은 이어 간다
        self.val_diag, self.val_diag_reason = _load(
            "val 진단 batch", build_eval_batches, cfg, self.manifest, self.fold, seed, "val",
            cfg["diagnostics"]["val_batches_stream"], also=(ValueError,))
        pos = {c: i for i, c in enumerate(self.val_ds.clip_ids)}
        self.val_diag_index = [[pos[c] for c in b] for b in self.val_diag.batches] if self.val_diag else None
        pin = device.type == "cuda"
        self.train_gen, self.val_gen = torch.Generator(), torch.Generator()
        self.train_loader = DataLoader(self.train_ds, batch_sampler=self.sampler, num_workers=num_workers,
                                       pin_memory=pin, worker_init_fn=_seed_worker, generator=self.train_gen)
        self.val_loader = DataLoader(self.val_ds, batch_size=cfg["runtime"]["eval_batch_size"], shuffle=False,
                                     drop_last=False, num_workers=num_workers, pin_memory=pin,
                                     worker_init_fn=_seed_worker, generator=self.val_gen)


# ---------- 모델과 최적화 ----------
def build_optimizer(model, model_type, cfg):
    """AdamW. 그룹 backbone(어댑터 포함, lr_backbone), classifier(lr_heads), projector(B만, lr_heads).
    weight decay는 모두 같다. 고정한 파라미터(requires_grad False, E3-W의 CNN 특징 추출기)는 넣지 않는다."""
    o = cfg["optimizer"]
    adapter = getattr(model, "adapter", None)
    backbone = (list(adapter.parameters()) if adapter is not None else []) + \
        [p for p in model.backbone.parameters() if p.requires_grad]
    groups = [{"name": "backbone", "params": backbone, "lr": o["lr_backbone"]},
              {"name": "classifier", "params": list(model.classifier.parameters()), "lr": o["lr_heads"]}]
    if model_type == "B":
        groups.append({"name": "projector", "params": list(model.projector.parameters()), "lr": o["lr_heads"]})
    grouped = [id(p) for g in groups for p in g["params"]]
    if len(grouped) != len(set(grouped)) or set(grouped) != {id(p) for p in model.parameters() if p.requires_grad}:
        raise RuntimeError("파라미터 그룹이 모델의 학습 파라미터를 정확히 한 번씩 덮지 않는다")
    return torch.optim.AdamW(groups, lr=o["lr_backbone"], weight_decay=o["weight_decay"])


def schedule_steps(cfg, steps_per_epoch):
    """(warmup step 수 W, 전체 step 수 S)."""
    return cfg["scheduler"]["warmup_epochs"] * steps_per_epoch, cfg["training"]["epochs"] * steps_per_epoch


def lr_factor(step, warmup, total):
    """0부터 센 optimizer step의 학습률 배율. s < W: (s + 1) / W, W <= s < S: 0.5 (1 + cos(pi (s - W) / (S - W))),
    s >= S: 0."""
    if step < warmup:
        return (step + 1) / warmup
    if step >= total:
        return 0.0
    return 0.5 * (1.0 + math.cos(math.pi * (step - warmup) / (total - warmup)))


def build_scheduler(optimizer, cfg, steps_per_epoch):
    """step 단위 LambdaLR. 배율 함수는 함수(클로저)라 state_dict에 들어가지 않고 last_epoch(지난 step 수)만 저장된다."""
    warmup, total = schedule_steps(cfg, steps_per_epoch)

    def factor(step):
        return lr_factor(step, warmup, total)

    return LambdaLR(optimizer, lr_lambda=factor)


def state_sha256(model, prefixes):
    """state_dict에서 prefixes로 시작하는 키를 정렬해 (키, dtype, shape, 값 바이트)를 이어 붙인 sha256."""
    h = hashlib.sha256()
    sd = model.state_dict()
    keys = sorted(k for k in sd if k.startswith(tuple(prefixes)))
    if not keys:
        raise ValueError(f"{prefixes}로 시작하는 키가 없다")
    for k in keys:
        t = sd[k].detach().to("cpu").contiguous()
        h.update(k.encode("utf-8") + b"\0" + str(t.dtype).encode() + b"\0" + str(tuple(t.shape)).encode() + b"\0")
        h.update(t.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def init_hashes(model, model_type):
    """학습 시작 전 초기 가중치. backbone과 분류 헤드, 어댑터(P2)는 A와 B가 같아야 한다. B는 projection head를 따로 남긴다."""
    out = {"backbone_classifier": state_sha256(model, ("backbone.", "classifier."))}
    if getattr(model, "adapter", None) is not None:
        out["adapter"] = state_sha256(model, ("adapter.",))
    if model_type == "B":
        out["projector"] = state_sha256(model, ("projector.",))
    return out


def compute_losses(model, model_type, x, n_real, soft, labels, speaker_ids, loss_cfg):
    """dict(logits, ce, hard_ce, sac, total, sac_stats, z). A는 sac, sac_stats, z가 None이고 total이 ce다.

    ce는 soft target CE(학습 손실), hard_ce는 VoiceVote 라벨의 CE(기록만, 기울기 없음)다. 모델에는 x와 n_real만 넣는다.
    speaker_ids는 B의 SAC에만 넘긴다 (A는 None을 넘긴다). SAC의 감정은 labels(VoiceVote)다.
    """
    h = model.forward_features(x, n_real)
    logits = model.classify(h)
    ce = soft_cross_entropy(logits, soft)
    with torch.no_grad():
        hard_ce = F.cross_entropy(logits.detach().float(), labels)
    if model_type == "A":
        if speaker_ids is not None:
            raise ValueError("모델 A에는 Speaker ID를 넘기지 않는다")
        return {"logits": logits, "ce": ce, "hard_ce": hard_ce, "sac": None, "total": ce, "sac_stats": None, "z": None}
    z = model.project(h)
    sac, stats = speaker_aware_contrastive_loss(z, labels, speaker_ids, loss_cfg["temperature"])
    return {"logits": logits, "ce": ce, "hard_ce": hard_ce, "sac": sac, "total": ce + loss_cfg["lambda_sac"] * sac,
            "sac_stats": stats, "z": z}


def group_grad_norms(optimizer, required=()):
    """{그룹 이름: L2 norm, "total": 전체}. backward 뒤에 부른다. gradient는 바꾸지 않는다.

    gradient가 하나도 없는 그룹은 건너뛴다. 다만 required에 있는 그룹(모델 B의 projector)에 gradient가 하나도 없으면
    RuntimeError다 (SAC가 backward에 들어가지 않았다는 뜻이므로 조용히 넘기지 않는다).
    """
    names, norms = [], []
    for g in optimizer.param_groups:
        grads = [p.grad.detach() for p in g["params"] if p.grad is not None]
        if not grads:
            continue
        names.append(g["name"])
        norms.append(torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(t.float()) for t in grads])))
    missing = [n for n in required if n not in names]
    if missing:
        raise RuntimeError(f"{missing} 그룹에 gradient가 하나도 없다 (모델 B의 total에 SAC가 들어가지 않았다)")
    if not norms:
        raise RuntimeError("gradient가 있는 파라미터가 없다")
    v = torch.stack(norms)
    vals = torch.cat([v, torch.linalg.vector_norm(v)[None]]).tolist()
    return {**dict(zip(names, vals[:-1])), "total": vals[-1]}


# ---------- 학습과 평가 ----------
class Run:
    """한 세션의 학습 상태."""

    def __init__(self, cfg, args, device, data, model, optimizer, scheduler):
        self.cfg, self.args, self.device, self.data = cfg, args, device, data
        self.model, self.optimizer, self.scheduler = model, optimizer, scheduler
        self.model_type, self.seed, self.fold = args.model, args.seed, args.fold
        self.loss_cfg, self.aug_cfg = cfg["loss"], cfg["augment"]
        self.margin = cfg["diagnostics"]["saturation_margin"]
        self.stream = cfg["runtime"]["seed_stream"]
        self.class_names = list(cfg["labels"]["class_names"])
        self.n_classes = cfg["labels"]["num_classes"]
        self.warmup, self.total_steps = schedule_steps(cfg, data.plan.steps_per_epoch)
        self.global_step = 0


def _batch_sha256(clip_ids):
    return sha256_bytes(("\n".join(clip_ids) + "\n").encode("utf-8"))


def _finite_or_none(v):
    return v if v is not None and math.isfinite(v) else None


def _train_masks(r, x_cpu, nr_cpu, epoch, step):
    """학습 batch의 증강 마스크 sha256 (step 기록의 specaug_sha256). log-mel은 CPU batch에 SpecAugment를 제자리로 넣는다.
    augment.name none(E3-W)은 모델이 (seed, fold, epoch, step)에서 시간 마스크를 정한다 (prepare_train_step)."""
    if r.aug_cfg.get("name") == "none":
        return r.model.prepare_train_step(nr_cpu, r.seed, r.fold, epoch, step)
    return spec_augment_(x_cpu, nr_cpu, r.aug_cfg, r.seed, r.fold, epoch, step)[1]


def train_one_epoch(r, epoch, max_steps=None):
    """epoch 하나(plan의 epoch - 1)를 학습한다. (요약 dict, step 행 목록). 멈춰야 하면 NonFiniteError."""
    model, opt, dev = r.model, r.optimizer, r.device
    is_b = r.model_type == "B"
    model.train()
    r.data.sampler.set_epoch(epoch - 1)  # iter(loader)보다 먼저
    r.data.train_gen.manual_seed(loader_seed(r.seed, r.stream, "train", epoch))
    lrs = {g["name"]: g["lr"] for g in opt.param_groups}
    rows, diags, correct, seen = [], [], 0, 0
    t_start = t_prev = time.perf_counter()
    batches = iter(r.data.train_loader)  # set_epoch 뒤에 만든다
    if max_steps is not None:  # smoke: 쓰지 않을 batch를 더 읽지 않는다
        batches = itertools.islice(batches, max_steps)
    for step, batch in enumerate(batches, start=1):
        x_cpu, nr_cpu = batch["x"], batch["n_real"]
        mask_sha = _train_masks(r, x_cpu, nr_cpu, epoch, step)
        x = x_cpu.to(dev, non_blocking=True)
        nr = nr_cpu.to(dev, non_blocking=True)
        q = batch["soft"].to(dev, non_blocking=True)
        y = batch["label"].to(dev, non_blocking=True)
        sid = batch["speaker_id"].to(dev, non_blocking=True) if is_b else None
        opt.zero_grad(set_to_none=True)
        out = compute_losses(model, r.model_type, x, nr, q, y, sid, r.loss_cfg)
        lr_scale = lr_factor(r.global_step, r.warmup, r.total_steps)
        if is_b:
            st = out["sac_stats"]
            ce_v, hce_v, sac_v, total_v, vaf, mpc, mnc = torch.stack([
                out["ce"].detach().float(), out["hard_ce"].float(), out["sac"].detach().float(),
                out["total"].detach().float(), st["valid_anchor_fraction"], st["mean_positive_count"],
                st["mean_negative_count"]]).tolist()
        else:
            ce_v, hce_v = torch.stack([out["ce"].detach().float(), out["hard_ce"].float()]).tolist()
            total_v = ce_v
            sac_v = vaf = mpc = mnc = None
        row = {"epoch": epoch, "step": step, "batch_size": int(y.numel()), "ce": ce_v, "hard_ce": hce_v, "sac": sac_v,
               "total": total_v, "lr_scale": lr_scale, "valid_anchor_fraction": vaf, "mean_positive_count": mpc,
               "mean_negative_count": mnc, "batch_clips_sha256": _batch_sha256(batch["clip_id"]),
               "specaug_sha256": mask_sha}
        losses = {k: v for k, v in (("ce", ce_v), ("sac", sac_v), ("total", total_v)) if v is not None}
        if not all(math.isfinite(v) for v in losses.values()):
            rows.append(row)
            raise NonFiniteError(epoch, step, "loss", losses, rows)
        if is_b:  # 진단 (기울기 없음, 기록 전용)
            d = sac_diagnostics(out["z"], y, sid, r.loss_cfg["temperature"], r.margin)
            diags.append(d)
            s = summarize_diagnostics([d])
            row.update({"sac_saturated_fraction": _finite_or_none(s["saturated_fraction"]),
                        "pos_cos_mean": _finite_or_none(s["pos_cos_mean"]),
                        "neg_cos_mean": _finite_or_none(s["neg_cos_mean"])})
        out["total"].backward()
        norms = group_grad_norms(opt, required=("projector",) if is_b else ())
        if not all(math.isfinite(v) for v in norms.values()):
            row["grad_norm_total"] = norms["total"]
            rows.append(row)
            raise NonFiniteError(epoch, step, "gradient norm", norms, rows)
        opt.step()
        r.scheduler.step()
        correct += int((out["logits"].detach().argmax(1) == y).sum())
        seen += int(y.numel())
        now = time.perf_counter()
        row.update({"grad_norm_total": norms["total"], "step_seconds": now - t_prev, "_norms": norms})
        t_prev = now
        rows.append(row)
        r.global_step += 1
    return _epoch_summary(r, epoch, rows, diags, lrs, correct, seen, time.perf_counter() - t_start), rows


def _mean(v):
    return float(np.mean(v)) if v else None


def _max(v):
    return float(np.max(v)) if v else None


def _epoch_summary(r, epoch, rows, diags, lrs, correct, seen, seconds):
    is_b = r.model_type == "B"
    out = {"epoch": epoch, "steps": len(rows), "samples_seen": seen,
           "train_ce_mean": _mean([x["ce"] for x in rows]), "train_hard_ce_mean": _mean([x["hard_ce"] for x in rows]),
           "train_total_mean": _mean([x["total"] for x in rows]),
           "train_accuracy": correct / seen if seen else None, "train_seconds": seconds}
    for name in GROUP_NAMES:
        out[f"lr_{name}"] = lrs.get(name)
    for name in ("total",) + GROUP_NAMES:
        vals = [x["_norms"][name] for x in rows if name in x["_norms"]]
        out[f"grad_norm_{name}_mean"], out[f"grad_norm_{name}_max"] = _mean(vals), _max(vals)
    if is_b:
        out["train_sac_mean"] = _mean([x["sac"] for x in rows])
        # epoch 평균의 비율 lambda * mean(SAC) / mean(CE). CE 평균이 0이면 정의하지 않는다 (빈 값)
        out["lambda_sac_over_ce"] = (r.loss_cfg["lambda_sac"] * out["train_sac_mean"] / out["train_ce_mean"]
                                     if out["train_ce_mean"] > 0 else None)
        vaf = [x["valid_anchor_fraction"] for x in rows]
        out["valid_anchor_fraction_mean"], out["valid_anchor_fraction_min"] = _mean(vaf), float(np.min(vaf))
        out["mean_positive_count"] = _mean([x["mean_positive_count"] for x in rows])
        out["mean_negative_count"] = _mean([x["mean_negative_count"] for x in rows])
        s = summarize_diagnostics(diags)
        out["train_sac_saturated_fraction"] = _finite_or_none(s["saturated_fraction"])
        out["train_pos_cos_mean"] = _finite_or_none(s["pos_cos_mean"])
        out["train_neg_cos_mean"] = _finite_or_none(s["neg_cos_mean"])
    return out


def val_diagnostics(r, max_batches=None):
    """B의 val 진단 (고정 batch, eval 모드, 기울기 없음). 고정 batch가 없거나 A면 None.

    {sac_mean, saturated_fraction, pos_cos_mean, neg_cos_mean, n_batches}. 유한하지 않은 값은 None으로 남긴다.
    """
    if r.model_type != "B" or r.data.val_diag_index is None:
        return None
    model, dev = r.model, r.device
    model.eval()
    idx = r.data.val_diag_index[:max_batches] if max_batches is not None else r.data.val_diag_index
    parts = []
    with torch.inference_mode():
        for rows in idx:
            b = default_collate([r.data.val_ds[i] for i in rows])
            x, nr = b["x"].to(dev, non_blocking=True), b["n_real"].to(dev, non_blocking=True)
            y, sid = b["label"].to(dev, non_blocking=True), b["speaker_id"].to(dev, non_blocking=True)
            z = model.project(model.forward_features(x, nr))
            parts.append(sac_diagnostics(z, y, sid, r.loss_cfg["temperature"], r.margin))
    s = summarize_diagnostics(parts)
    return {**{k: _finite_or_none(v) for k, v in s.items()}, "n_batches": len(parts)}


def evaluate(r, epoch, max_batches=None):
    """val을 순서대로 예측한다. model.eval(), torch.inference_mode(), FP32.

    hard CE(VoiceVote)와 soft CE는 모은 float32 logits로 CPU float64에서 계산한다. 예측은 argmax(같은 값이면 앞 클래스).
    B는 val 진단(val_diagnostics)도 낸다 (diag, A는 None).
    """
    model, dev = r.model, r.device
    model.eval()
    r.data.val_gen.manual_seed(loader_seed(r.seed, r.stream, "val", epoch))
    logits_all, y_all, q_all = [], [], []
    batches = iter(r.data.val_loader)
    if max_batches is not None:  # smoke: 쓰지 않을 batch를 더 읽지 않는다
        batches = itertools.islice(batches, max_batches)
    with torch.inference_mode():
        for batch in batches:
            x, nr = batch["x"].to(dev, non_blocking=True), batch["n_real"].to(dev, non_blocking=True)
            logits = model.classify(model.forward_features(x, nr))
            logits_all.append(logits.float().cpu())
            y_all.append(batch["label"])
            q_all.append(batch["soft"])
    logits, y, q = torch.cat(logits_all), torch.cat(y_all), torch.cat(q_all)
    ce = float(F.cross_entropy(logits.double(), y))
    soft_ce = float(soft_cross_entropy(logits.double(), q.double()))
    pred = logits.argmax(1)
    m = classification_metrics(y.numpy(), pred.numpy(), r.n_classes, r.class_names)
    return {"val_ce": ce, "val_soft_ce": soft_ce, "val_accuracy": m["accuracy"], "val_macro_f1": m["macro_f1"],
            "val_uar": m["uar"], "metrics": m, "diag": val_diagnostics(r, max_batches)}


# ---------- 기록 파일 ----------
def train_log_columns(class_names):
    return TRAIN_LOG_HEAD + tuple(f"val_recall_{c}" for c in class_names) + TRAIN_LOG_TAIL


def _fmt(v):
    if v is None:
        return ""
    if isinstance(v, bool):
        return "1" if v else "0"
    if isinstance(v, float):
        return repr(v)
    return str(v)


def _append_text(path, text):
    with open(path, "a", encoding="utf-8", newline="") as fp:
        fp.write(text)
        fp.flush()
        os.fsync(fp.fileno())


def _atomic_write(path, data):
    tmp = path.with_name(f"{path.name}.tmp{os.getpid()}")
    with open(tmp, "wb") as fp:
        fp.write(data)
        fp.flush()
        os.fsync(fp.fileno())
    os.replace(tmp, path)


def append_csv(path, columns, rows):
    """행을 이어 쓴다. 새 파일이면 머리글부터. 머리글이 다르면 RunError. 모르는 열이 있으면 ValueError."""
    columns = list(columns)
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    if path.exists():
        with open(path, encoding="utf-8", newline="") as fp:
            head = fp.readline().rstrip("\n")
        if head != ",".join(columns):
            raise RunError(f"{path.name}의 열이 지금 코드의 열과 다르다")
    else:
        w.writerow(columns)
    for row in rows:
        extra = set(row) - set(columns) - {"_norms"}
        if extra:
            raise ValueError(f"{path.name}에 없는 열: {sorted(extra)}")
        w.writerow([_fmt(row.get(c)) for c in columns])
    _append_text(path, buf.getvalue())


def append_jsonl(path, objs):
    """NaN과 Infinity는 쓰지 않는다 (JSON 표준에 없다. 들어오면 ValueError)."""
    _append_text(path, "".join(json.dumps(o, ensure_ascii=False, allow_nan=False) + "\n" for o in objs))


def _truncate_lines(path, keep_line, header=False):
    """keep_line(line)이 False인 줄과 끝 줄바꿈이 없는 마지막 줄(쓰다 끊긴 줄)을 지운다. 지운 줄 수.

    header가 True면 첫 줄(csv 머리글)은 끊기지 않았으면 남긴다. 기록은 항상 줄 단위로 줄바꿈까지 쓰므로 끝 줄바꿈이 없는
    줄은 끊긴 쓰기에서만 생긴다.
    """
    if not path.exists():
        return 0
    lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    kept = [ln for i, ln in enumerate(lines)
            if ln.endswith("\n") and ((header and i == 0) or keep_line(ln))]
    if len(kept) != len(lines):
        _atomic_write(path, "".join(kept).encode("utf-8"))
    return len(lines) - len(kept)


def _csv_epoch(line):
    return int(next(csv.reader([line]))[0])


def truncate_records(out_dir, max_epoch):
    """last.pt의 epoch보다 뒤(끊긴 epoch)의 기록 행과 쓰다 끊긴 줄을 지운다. {파일: 지운 행 수}.

    읽을 수 없는 행이 남아 있으면 RunError (지우지 않고 사람이 확인한다).
    """
    out = {}
    try:
        for name in (TRAIN_LOG, STEP_LOG):
            out[name] = _truncate_lines(out_dir / name, lambda ln: _csv_epoch(ln) <= max_epoch, header=True)
        out[VAL_LOG] = _truncate_lines(out_dir / VAL_LOG, lambda ln: json.loads(ln)["epoch"] <= max_epoch)
    except (ValueError, KeyError, TypeError, IndexError, StopIteration) as e:
        raise RunError(f"{out_dir}: 기록 파일에 읽을 수 없는 행이 있다 ({type(e).__name__}: {e})") from e
    return out


def _read_csv(path):
    with open(path, encoding="utf-8", newline="") as fp:
        return list(csv.DictReader(fp))


def check_records(out_dir, max_epoch):
    """기록에 epoch 1..max_epoch가 한 번씩 있고 step 수가 train_log와 맞는지. 어기면 RunError."""
    want = list(range(1, max_epoch + 1))
    try:
        tl = _read_csv(out_dir / TRAIN_LOG) if (out_dir / TRAIN_LOG).exists() else []
        vm = [json.loads(ln) for ln in (out_dir / VAL_LOG).read_text(encoding="utf-8").splitlines()] \
            if (out_dir / VAL_LOG).exists() else []
        sl = _read_csv(out_dir / STEP_LOG) if (out_dir / STEP_LOG).exists() else []
        tl_epochs = [int(x["epoch"]) for x in tl]
        vm_epochs = [int(x["epoch"]) for x in vm]
        steps = {}
        for x in sl:
            steps.setdefault(int(x["epoch"]), []).append(int(x["step"]))
        tl_steps = [int(t["steps"]) for t in tl]
    except (ValueError, KeyError, TypeError) as e:
        raise RunError(f"{out_dir}: 기록 파일을 읽을 수 없다 ({type(e).__name__}: {e})") from e
    problems = []
    if tl_epochs != want:
        problems.append(f"{TRAIN_LOG}의 epoch가 1~{max_epoch}가 아니다")
    if vm_epochs != want:
        problems.append(f"{VAL_LOG}의 epoch가 1~{max_epoch}가 아니다")
    if sorted(steps) != want or any(steps[e] != list(range(1, n + 1))
                                    for e, n in zip(tl_epochs, tl_steps) if e in steps):
        problems.append(f"{STEP_LOG}의 epoch와 step이 {TRAIN_LOG}와 맞지 않는다")
    if problems:
        raise RunError(f"{out_dir}: 기록이 체크포인트(epoch {max_epoch})와 맞지 않는다 {problems}")


# ---------- 체크포인트 ----------
def save_checkpoint(obj, path):
    """임시 파일에 쓴 뒤 os.replace (세션이 끊겨도 깨진 파일이 남지 않게)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp{os.getpid()}")
    with open(tmp, "wb") as fp:
        torch.save(obj, fp)
        fp.flush()
        os.fsync(fp.fileno())
    os.replace(tmp, path)


def load_checkpoint(path):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(ck, dict) or ck.get("format") != CKPT_FORMAT:
        raise RunError(f"{path}: 체크포인트 형식이 {CKPT_FORMAT}가 아니다")
    return ck


def best_from_last(last):
    """last 체크포인트(그 epoch가 best일 때)에서 best 체크포인트를 만든다."""
    if last["epoch"] != last["best_epoch"]:
        raise ValueError("last의 epoch가 best epoch가 아니다")
    return {**{k: last[k] for k in BEST_KEYS}, "kind": "best"}


def check_resume_identity(ck, identity, code, allow_commit_change):
    """체크포인트와 지금 실행의 식별 정보 대조. 다르면 RunError. 커밋이 다르고 허용했으면 (옛 커밋, 새 커밋)."""
    if ck.get("kind") != "last":
        raise RunError("resume은 last 체크포인트에서만 한다")
    saved = ck.get("identity", {})
    bad = [k for k in IDENTITY_KEYS if saved.get(k) != identity[k]]
    if set(saved) != set(identity):
        bad.append(f"키 {sorted(set(saved) ^ set(identity))}")
    if bad:
        raise RunError(f"체크포인트와 지금 실행이 다르다: {bad}. resume하지 않는다")
    if ck.get("code_commit") != code["commit"]:
        if not allow_commit_change:
            raise RunError(f"체크포인트의 코드 커밋 {ck.get('code_commit')}와 지금 커밋 {code['commit']}가 다르다. "
                           "이어 가려면 --allow-commit-change를 쓴다")
        return ck.get("code_commit"), code["commit"]
    return None


# ---------- run_meta ----------
def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _jsonable_args(args):
    return {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}


def make_identity(args, cfg_sha256, cfg, data, model, weights, device):
    return {
        "fold_id": args.fold, "seed": args.seed, "model_type": args.model,
        "config_sha256": cfg_sha256, "feature_config_sha256": feature_config_hash(cfg),
        "manifest_sha256": data.manifest.sha256, "fold_file_sha256": data.fold.sha256,
        "train_clip_list_sha256": data.train_clip_list_sha256, "val_clip_list_sha256": data.val_clip_list_sha256,
        "cache_data_sha256": data.cache.data_sha256,
        "norm_mean": data.stats.mean if data.stats is not None else None,  # 파형 입력(E3-W)은 정규화 통계가 없다
        "norm_std": data.stats.std if data.stats is not None else None,
        "norm_stats_clip_list_sha256": data.stats.clip_list_sha256 if data.stats is not None else None,
        "soft_labels_sha256": data.soft.sha256,
        "plan_data_sha256": data.plan.meta["data"]["sha256"], "plan_meta_sha256": sha256_bytes(data.plan.meta_bytes),
        "batch_plan_seed": data.plan.seed,
        "val_diag_batches_sha256": data.val_diag.sha256 if data.val_diag else None,
        "pretrained": bool(model.pretrained), "pretrained_weights_sha256": weights["sha256"] if weights else None,
        "device_type": device.type,
    }


PLAN_SUMMARY_KEYS = ("config_share", "batch_size_counts", "mean_batch_size", "share_batch_size_ge_stop_min",
                     "valid_anchor_fraction_mean", "valid_anchor_fraction_min", "all_anchors_valid",
                     "mean_positive_count", "mean_negative_count", "samples_per_epoch", "class_exposure_share",
                     "coverage_mean", "n_never_drawn")


def make_run_meta(r, identity, cfg_path, code, weights, init_sha, seeds, det, records, session):
    cfg, data, model = r.cfg, r.data, r.model
    plan, st = data.plan, data.stats
    vd = data.val_diag
    return {
        "format": RUN_META_FORMAT,
        "note": "src/train.py가 쓴다. sessions는 처음 실행과 resume마다 한 항목이다",
        "fold_id": r.args.fold, "seed": r.seed, "model_type": r.model_type, "run_group": r.args.run_group,
        "mode": session["mode"],
        "started_at": session["started_at"],
        "argv": session["argv"], "args": session["args"],
        "code": code,
        "device": session["device"],
        "packages": session["packages"],
        "identity": identity,
        "config": {"file": str(cfg_path), "sha256": identity["config_sha256"],
                   "feature_config_sha256": identity["feature_config_sha256"],
                   "channel_mode": cfg["input"].get("channel_mode"),
                   **({"input_kind": input_kind(cfg)} if input_kind(cfg) != "logmel" else {})},
        "data": {"manifest_sha256": data.manifest.sha256, "fold_file_sha256": data.fold.sha256,
                 "train_clip_list_sha256": data.train_clip_list_sha256,
                 "val_clip_list_sha256": data.val_clip_list_sha256,
                 "n_train_clips": len(data.train_ds), "n_val_clips": len(data.val_ds),
                 "n_train_speakers": len(data.fold.train), "n_val_speakers": len(data.fold.val),
                 "cache_format": data.cache.meta.get("cache_format"), "cache_data_sha256": data.cache.data_sha256,
                 "cache_index_sha256": data.cache.meta.get("index_sha256"),
                 "soft_labels_sha256": data.soft.sha256,
                 **({"clip_filter": data.manifest.clip_filter} if data.manifest.clip_filter is not None else {})},
        "norm_stats": {"file_sha256": data.stats_file_sha256, "fold_id": st.fold_id, "mean": st.mean, "std": st.std,
                       "n_clips": st.n_clips, "n_real_frames": st.n_real_frames, "n_pad_frames": st.n_pad_frames,
                       "clip_list_sha256": st.clip_list_sha256, "cache_data_sha256": st.cache_data_sha256}
        if st is not None else None,
        "batch_plan": {"seed": plan.seed, "derived_seed": plan.meta["rng"]["derived_seed"],
                       "data_sha256": plan.meta["data"]["sha256"], "meta_sha256": sha256_bytes(plan.meta_bytes),
                       "epochs_in_file": plan.epochs, "epochs_used": cfg["training"]["epochs"],
                       "epochs_used_rule": "plan의 epoch 0 ~ training.epochs - 1 (앞쪽)",
                       "steps_per_epoch": plan.steps_per_epoch, "shape": plan.meta["data"]["shape"],
                       "stats_all_plan_epochs": {k: plan.meta["stats"][k] for k in PLAN_SUMMARY_KEYS
                                                 if k in plan.meta["stats"]},
                       "stop_criterion": plan.meta["stop_criterion"]},
        "val_diagnostic_batches": ({"sha256": vd.sha256, "n_batches": len(vd.batches), "stream": vd.stream,
                                    "derived_seed": vd.derived_seed, "n_speakers": vd.n_speakers,
                                    "n_emotions": vd.n_emotions} if vd else {"sha256": None,
                                                                            "reason": data.val_diag_reason}),
        "model": {"type": r.model_type, "pretrained": bool(model.pretrained), "weights": weights,
                  "channel_mode": getattr(model, "channel_mode", None), "init_sha256": init_sha,
                  "n_params": sum(p.numel() for p in model.parameters()),
                  "projection_seed": getattr(model, "projection_seed", None),
                  **(model.meta_record() if hasattr(model, "meta_record") else {})},
        "optimizer": {"name": type(r.optimizer).__name__,
                      "param_groups": [{k: (list(v) if isinstance(v, tuple) else v) for k, v in g.items()
                                        if k not in ("params", "initial_lr")}
                                       | {"n_params": sum(p.numel() for p in g["params"]),
                                          "base_lr": g.get("initial_lr")}
                                       for g in r.optimizer.param_groups]},
        "scheduler": {"name": SUPPORTED_SCHEDULER, "implementation": type(r.scheduler).__name__,
                      "warmup_epochs": cfg["scheduler"]["warmup_epochs"], "warmup_steps": r.warmup,
                      "total_steps": r.total_steps, "steps_per_epoch": plan.steps_per_epoch,
                      "rule": "배율 (s+1)/W (s < W), 0.5(1+cos(pi(s-W)/(S-W))) (W <= s < S). optimizer step마다 한 번"},
        "loss": {"type": "soft CE" if r.model_type == "A" else "soft CE + lambda_sac * SAC", **dict(cfg["loss"])},
        "augment": dict(cfg["augment"]),
        "training": {"epochs": cfg["training"]["epochs"], "precision": cfg["training"]["precision"],
                     "checkpoint_metric": cfg["training"]["checkpoint_metric"],
                     "eval_batch_size": cfg["runtime"]["eval_batch_size"], "num_workers": session["num_workers"]},
        "diagnostics": dict(cfg["diagnostics"]),
        "determinism": {"seed_stream": r.stream, "seeds": seeds, **det,
                        "loader_seed_rule": "derive_seed(seed, '{seed_stream}/{train|val}_loader/epoch_{epoch}')",
                        "specaugment_seed_rule": "derive_seed(seed, '{augment.rng_stream}/fold_{f}/epoch_{e}/step_{s}')",
                        "worker_init": "numpy와 random을 torch.initial_seed() % 2**32로"},
        "class_mapping": class_mapping(cfg),
        "external": records,
        "data_sources": data.sources.record() if data.sources is not None else None,
        "sessions": [session],
    }


def class_mapping(cfg):
    lab = cfg["labels"]
    return {"codes": list(lab["codes"]), "class_names": list(lab["class_names"]),
            "label_id": {c: i for i, c in enumerate(lab["codes"])}}


def write_json(path, obj):
    _atomic_write(path, json_bytes(obj))


# ---------- 실행 ----------
def check_out_dir(out_dir, resume, smoke):
    """실행 폴더 상태가 이번 실행과 맞는지. 어기면 RunError (scripts/run_pair.py도 시작 전에 부른다).

    smoke면 폴더가 없거나 비어 있어야 한다. resume이면 failure.json이 없고 last.pt, run_meta.json, config.yaml이 있어야
    한다. 새 실행이면 smoke/ 말고는 기록이 없어야 한다.
    """
    if smoke:
        if out_dir.exists() and any(out_dir.iterdir()):
            raise RunError(f"{out_dir}에 이미 smoke 기록이 있다. 덮어쓰지 않는다")
        return
    if resume:
        if (out_dir / FAILURE).exists():
            raise RunError(f"{out_dir / FAILURE}가 있다. 멈춘 원인을 확인하기 전에는 이어 가지 않는다")
        missing = [p for p in (out_dir / CKPT_DIR / LAST, out_dir / RUN_META, out_dir / CONFIG_COPY) if not p.is_file()]
        if missing:
            raise RunError(f"{[str(p) for p in missing]}가 없어 resume할 수 없다 (첫 epoch가 끝나기 전에 끊긴 실행은 "
                           "폴더를 지우고 처음부터 다시 실행한다)")
        return
    if out_dir.exists() and any(p.name != SMOKE_DIR for p in out_dir.iterdir()):
        raise RunError(f"{out_dir}에 이미 기록이 있다. 덮어쓰지 않는다 (이어 가려면 --resume)")


def _session(args, argv, code, device, records, nw, mode, start_epoch):
    return {"started_at": _now(), "mode": mode, "resume": bool(args.resume), "start_epoch": start_epoch,
            "stop_after_epoch": args.stop_after_epoch, "argv": list(argv), "args": _jsonable_args(args),
            "code": code, "device": device_info(device), "packages": package_info(), "external": records,
            "num_workers": nw}


def _write_failure(out_dir, err, r):
    """step 행과 failure.json을 쓴다. epoch 단위로 멈췄으면(val CE. err.step이 None) step과 global_step은 null이다."""
    rows = [x for x in err.rows]
    if rows:
        append_csv(out_dir / STEP_LOG, STEP_LOG_COLUMNS, rows)
    out = {"time": _now(), "epoch": err.epoch, "step": err.step,
           "global_step": r.global_step + 1 if err.step is not None else None, "where": err.where,
           "values": {k: (v if v is None or math.isfinite(v) else repr(v)) for k, v in err.values.items()},
           "note": ("where의 값(학습 loss, gradient norm, val CE)이 유한하지 않아 멈췄다. 값을 바꾸거나 step을 건너뛰지 "
                    "않았다. 이 epoch의 step 행은 멈춘 step까지 step_log.csv에 있다 (val에서 멈췄으면 그 epoch의 step 전부)")}
    write_json(out_dir / FAILURE, out)


def _finish_session(out_dir, status, last_epoch):
    path = out_dir / RUN_META
    meta = json.loads(path.read_text(encoding="utf-8"))
    meta["sessions"][-1]["end"] = {"status": status, "ended_at": _now(), "last_epoch": last_epoch}
    write_json(path, meta)


def _val_record(epoch, metric, value, is_best, val):
    return {"epoch": epoch, "checkpoint_metric": metric, "value": value, "is_best": is_best, "val_ce": val["val_ce"],
            "val_soft_ce": val["val_soft_ce"], "val_diag": val["diag"], **val["metrics"]}


def run(args, argv, sources=None):
    """학습 한 세션. sources(DataSources)는 테스트 전용이다 (명령행에는 없다)."""
    cfg_path = Path(args.config)
    cfg, cfg_bytes = read_config(cfg_path)
    check_train_config(cfg)
    check_args(args, cfg)
    records = parse_records(args.record)
    device = resolve_device(args.device)
    smoke = args.smoke_steps is not None
    runs_dir = resolve_runs_dir(cfg, args.runs_dir)
    run_dir = runs_dir / args.run_group / run_name(args.fold, args.seed, args.model)
    out_dir = run_dir / SMOKE_DIR if smoke else run_dir
    check_out_dir(out_dir, args.resume, smoke)
    code = resolve_commit(device, smoke, runs_dir)

    if device.type == "cuda":
        torch.cuda.set_device(device)
    set_cpu_threads(cfg["runtime"]["torch_threads"])
    det = set_determinism(cfg)
    seeds = seed_everything(args.seed, cfg["runtime"]["seed_stream"])
    nw = cfg["runtime"]["num_workers"] if args.num_workers is None else args.num_workers
    plans_dir = Path(args.plans_dir) if args.plans_dir is not None else repo_path(cfg["sampler"]["batch_plans_dir"])
    pretrained = bool(cfg["model"]["pretrained"]) and not args.no_pretrained
    # 사전학습 가중치 파일은 build_model보다 먼저 확인한다. hub 캐시에 없으면 build_model이 내려받기를 시도하므로
    # 그 전에 RunError(종료 코드 2)로 멈춘다
    weights = backbone_weights_record(cfg) if pretrained else None
    data = Data(cfg, args.fold, args.seed, plans_dir, device, nw, sources, partial_cache_ok=smoke)
    if smoke and args.smoke_steps > data.plan.steps_per_epoch:
        raise RunError(f"--smoke-steps {args.smoke_steps}가 epoch당 step 수 {data.plan.steps_per_epoch}보다 크다")

    model = build_model(args.model, cfg, args.seed, pretrained=pretrained)
    init_sha = init_hashes(model, args.model)
    identity = make_identity(args, sha256_bytes(cfg_bytes), cfg, data, model, weights, device)
    model.to(device)
    optimizer = build_optimizer(model, args.model, cfg)
    scheduler = build_scheduler(optimizer, cfg, data.plan.steps_per_epoch)
    r = Run(cfg, args, device, data, model, optimizer, scheduler)
    metric = cfg["training"]["checkpoint_metric"]
    epochs = cfg["training"]["epochs"]
    best_value, best_epoch, start = -math.inf, None, 0
    commit_history = [code["commit"]]
    end = 1 if smoke else (args.stop_after_epoch or epochs)

    if args.resume:
        ck = load_checkpoint(out_dir / CKPT_DIR / LAST)
        change = check_resume_identity(ck, identity, code, args.allow_commit_change)
        meta = json.loads((out_dir / RUN_META).read_text(encoding="utf-8"))
        if meta.get("identity") != identity:
            raise RunError("run_meta.json의 식별 정보가 체크포인트, 지금 실행과 다르다")
        if meta["model"]["init_sha256"] != init_sha:
            raise RunError("같은 seed로 만든 초기 가중치가 run_meta.json의 값과 다르다")
        if (out_dir / CONFIG_COPY).read_bytes() != cfg_bytes:
            raise RunError(f"{CONFIG_COPY} 사본이 지금 설정 파일과 다르다")
        if ck["epoch"] > end:
            raise RunError(f"이미 epoch {ck['epoch']}까지 끝났다. 요청한 마지막 epoch {end}가 그보다 앞이다")
        model.load_state_dict(ck["model_state"])
        optimizer.load_state_dict(ck["optimizer_state"])
        scheduler.load_state_dict(ck["scheduler_state"])
        if scheduler.last_epoch != ck["global_step"]:
            raise RunError(f"체크포인트 scheduler의 step 수 {scheduler.last_epoch}가 global_step {ck['global_step']}와 다르다")
        restore_rng_state(ck["rng_state"], device)
        start, best_value, best_epoch = ck["epoch"], ck["best_val_metric"], ck["best_epoch"]
        r.global_step = ck["global_step"]
        commit_history = list(ck["code_commit_history"]) + ([code["commit"]] if change else [])
        dropped = truncate_records(out_dir, start)
        check_records(out_dir, start)
        best_path = out_dir / CKPT_DIR / BEST
        best_note = None
        best_ck = load_checkpoint(best_path) if best_path.is_file() else None
        if best_ck is None or best_ck["epoch"] != best_epoch:
            if best_epoch != start:
                raise RunError(f"best 체크포인트(epoch {best_ck and best_ck['epoch']})가 last의 best epoch {best_epoch}와 "
                               "다르고 다시 만들 수 없다")
            save_checkpoint(best_from_last(ck), best_path)
            best_note = f"best.pt를 last.pt(epoch {start})에서 다시 만들었다"
        elif best_ck.get("identity") != identity:
            raise RunError("best 체크포인트의 식별 정보가 지금 실행과 다르다")
        session = _session(args, argv, code, device, records, nw, "train", start)
        session.update({"commit_change": list(change) if change else None, "dropped_log_rows": dropped,
                        "best_regenerated": best_note})
        if start == end:  # 학습할 epoch가 없다. 기록과 best.pt를 맞추는 일만 했다
            session["end"] = {"status": "nothing_to_do", "ended_at": _now(), "last_epoch": start}
        meta["sessions"].append(session)
        write_json(out_dir / RUN_META, meta)
        if start == end:
            print(f"이미 epoch {start}까지 끝났다. 학습할 epoch가 없다"
                  + (f" ({best_note})" if best_note else ""), flush=True)
            return EXIT_OK
    else:
        out_dir.mkdir(parents=True, exist_ok=True)
        _atomic_write(out_dir / CONFIG_COPY, cfg_bytes)
        session = _session(args, argv, code, device, records, nw, "smoke" if smoke else "train", 0)
        meta = make_run_meta(r, identity, cfg_path, code, weights, init_sha, seeds, det, records, session)
        if smoke:
            meta["smoke_steps"] = args.smoke_steps
        write_json(out_dir / RUN_META, meta)

    columns = train_log_columns(r.class_names)
    epoch = start
    try:
        for epoch in range(start + 1, end + 1):
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            t0 = time.perf_counter()
            summ, rows = train_one_epoch(r, epoch, max_steps=args.smoke_steps)
            t1 = time.perf_counter()
            val = evaluate(r, epoch, max_batches=1 if smoke else None)
            bad = {k: val[k] for k in ("val_ce", "val_soft_ce") if not math.isfinite(val[k])}
            if bad:  # 기록하기 전에 멈춘다 (val_metrics.jsonl에 NaN을 쓰지 않는다)
                raise NonFiniteError(epoch, None, "val CE", bad, rows)
            t2 = time.perf_counter()
            value = val[metric]
            is_best = None if smoke else value > best_value
            if is_best:
                best_value, best_epoch = value, epoch
            summ.update({k: val[k] for k in ("val_ce", "val_soft_ce", "val_accuracy", "val_macro_f1", "val_uar")})
            summ.update({f"val_recall_{c}": v for c, v in zip(r.class_names, val["metrics"]["per_class"]["recall"])})
            if val["diag"] is not None:
                summ.update({f"val_diag_{k}": val["diag"][k]
                             for k in ("sac_mean", "saturated_fraction", "pos_cos_mean", "neg_cos_mean")})
            cuda = device.type == "cuda"
            summ.update({"val_seconds": t2 - t1, "epoch_seconds": time.perf_counter() - t0, "is_best": is_best,
                         "peak_vram_mb": torch.cuda.max_memory_allocated(device) / 2 ** 20 if cuda else None,
                         "peak_vram_reserved_mb": torch.cuda.max_memory_reserved(device) / 2 ** 20 if cuda else None})
            append_csv(out_dir / STEP_LOG, STEP_LOG_COLUMNS, rows)
            append_csv(out_dir / TRAIN_LOG, columns, [summ])
            append_jsonl(out_dir / VAL_LOG, [_val_record(epoch, metric, value, is_best, val)])
            print(f"[{args.model} fold {args.fold} seed {args.seed}] epoch {epoch}/{epochs} "
                  f"CE {summ['train_ce_mean']:.4f} SAC {summ.get('train_sac_mean')} val F1 {value:.4f} "
                  f"UAR {val['val_uar']:.4f} best {best_epoch} ({t1 - t0:.1f}s + {t2 - t1:.1f}s)", flush=True)
            if smoke:
                continue
            last = {
                "format": CKPT_FORMAT, "kind": "last", "fold_id": args.fold, "seed": args.seed,
                "model_type": args.model, "epoch": epoch, "global_step": r.global_step,
                "model_state": model.state_dict(), "optimizer_state": optimizer.state_dict(),
                "scheduler_state": scheduler.state_dict(),
                "best_val_metric": best_value, "best_epoch": best_epoch, "checkpoint_metric": metric,
                "batch_plan_seed": data.plan.seed, "config": cfg, "class_mapping": class_mapping(cfg),
                "identity": identity, "code_commit": code["commit"], "code_commit_history": commit_history,
                "rng_state": rng_state(device),
                "val_metrics": {k: v for k, v in _val_record(epoch, metric, value, is_best, val).items()
                                if k != "is_best"},
            }
            save_checkpoint(last, out_dir / CKPT_DIR / LAST)
            if is_best:
                save_checkpoint(best_from_last(last), out_dir / CKPT_DIR / BEST)
    except NonFiniteError as e:
        _write_failure(out_dir, e, r)
        _finish_session(out_dir, "failed", epoch - 1)
        raise
    status = "smoke_done" if smoke else ("completed" if end == epochs else "stopped_after_epoch")
    _finish_session(out_dir, status, end)
    return EXIT_OK


def main(argv=None, *, sources=None):
    """명령행 진입점. 종료 코드: 0 정상, 2 설정, 인자, 입력 데이터, 기록 문제로 시작하지 않음, 3 유한하지 않은 값으로 멈춤
    (failure.json의 where로 구분한다).

    argparse가 거부한 인자는 argparse의 SystemExit(2)다. sources는 테스트 전용이다 (명령행에는 없다).
    """
    argv = list(sys.argv[1:] if argv is None else argv)
    args = build_parser().parse_args(argv)
    try:
        return run(args, argv, sources)
    except RunError as e:
        print(f"오류: {e}", file=sys.stderr, flush=True)
        return EXIT_RUN_ERROR
    except NonFiniteError as e:
        print(f"멈춤: {e}", file=sys.stderr, flush=True)
        return EXIT_NONFINITE


# ---------- A와 B 실행 대조 ----------
def _read_run_meta(run_dir):
    p = Path(run_dir) / RUN_META
    if not p.is_file():
        raise FileNotFoundError(f"{p}가 없다")
    return json.loads(p.read_text(encoding="utf-8"))


def _step_values(run_dir, column):
    p = Path(run_dir) / STEP_LOG
    if not p.is_file():
        return {}
    return {(int(x["epoch"]), int(x["step"])): x.get(column) for x in _read_csv(p)}


def _train_log_rows(run_dir):
    p = Path(run_dir) / TRAIN_LOG
    return _read_csv(p) if p.is_file() else []


def check_pair(run_dir_a, run_dir_b):
    """A 실행 폴더와 B 실행 폴더가 같은 조건인지 대조한다. 어긋난 항목 목록 (비었으면 같다).

    보는 것: 모델 종류(A, B), 식별 정보(IDENTITY_KEYS. fold, seed, 설정 sha256, 전처리 설정 해시, manifest, fold 파일,
    train과 val clip 목록, 캐시 데이터, 정규화 통계, soft label, batch plan, val 진단 batch, pretrained 여부와 가중치
    sha256, device 종류), 입력 위치(data_sources, 테스트용 주입), 초기 backbone과 분류 헤드의 sha256, 어댑터(P2)의 초기
    sha256, 세션별 코드 커밋(unknown이면 어긋남), 커밋되지 않은 변경(dirty, 어긋남으로 센다), 패키지 버전, 마지막 세션의
    종료 상태(completed와 nothing_to_do는 둘 다 끝까지 간 실행이라 같은 것으로 본다. 그 밖의 상태나 종료 기록 없음은 상대와
    같을 때만 같다), failure.json 유무, train_log.csv의 마지막 epoch, step_log.csv의 (epoch, step) 집합, 두 실행에 모두
    있는 (epoch, step)의 batch clip sha256과 SpecAugment 마스크 sha256, 학습률 배율.
    """
    a, b = _read_run_meta(run_dir_a), _read_run_meta(run_dir_b)
    out = []
    if a.get("model_type") != "A" or b.get("model_type") != "B":
        out.append(f"model_type: {a.get('model_type')}, {b.get('model_type')} (A, B여야 한다)")
    ia, ib = a.get("identity", {}), b.get("identity", {})
    for k in IDENTITY_KEYS:
        if k != "model_type" and ia.get(k) != ib.get(k):
            out.append(f"{k}: {ia.get(k)!r} != {ib.get(k)!r}")
    if a.get("data_sources") != b.get("data_sources"):
        out.append(f"data_sources: {a.get('data_sources')!r} != {b.get('data_sources')!r}")
    for key, what in (("backbone_classifier", "초기 backbone과 분류 헤드"), ("adapter", "초기 어댑터")):
        if a["model"]["init_sha256"].get(key) != b["model"]["init_sha256"].get(key):
            out.append(f"init_sha256.{key}: {what}가 다르다")
    ca = [s["code"]["commit"] for s in a["sessions"]]
    cb = [s["code"]["commit"] for s in b["sessions"]]
    if sorted(set(ca)) != sorted(set(cb)):
        out.append(f"code_commit: {ca} != {cb}")
    if "unknown" in ca + cb:
        out.append("code_commit: unknown이 있어 코드가 같은지 확인할 수 없다")
    for name, m in (("A", a), ("B", b)):
        if any(s["code"].get("dirty") for s in m["sessions"]):
            out.append(f"dirty: {name} 실행에 커밋되지 않은 변경이 있어 코드가 같은지 확인할 수 없다")
    keys = compared_package_keys([s["packages"] for s in a["sessions"] + b["sessions"]])
    pa = [{k: s["packages"].get(k) for k in keys} for s in a["sessions"]]
    pb = [{k: s["packages"].get(k) for k in keys} for s in b["sessions"]]
    if any(x != pa[0] for x in pa + pb):
        out.append(f"packages: {pa} != {pb}")
    sa, sb = ((m["sessions"][-1].get("end") or {}).get("status") for m in (a, b))
    if END_STATUS_SAME.get(sa, sa) != END_STATUS_SAME.get(sb, sb):
        out.append(f"end_status: A {sa!r}, B {sb!r} (마지막 세션의 종료 상태)")
    failed = [name for name, d in (("A", run_dir_a), ("B", run_dir_b)) if (Path(d) / FAILURE).exists()]
    if failed:
        out.append(f"failure: {FAILURE}가 {failed} 실행에 있다")
    ta, tb = _train_log_rows(run_dir_a), _train_log_rows(run_dir_b)
    la, lb = (max((int(x["epoch"]) for x in t), default=None) for t in (ta, tb))
    if la != lb:
        out.append(f"last_epoch: A {la}, B {lb} ({TRAIN_LOG}의 마지막 epoch)")
    ha, hb = _step_values(run_dir_a, "batch_clips_sha256"), _step_values(run_dir_b, "batch_clips_sha256")
    if set(ha) != set(hb):
        only_a, only_b = sorted(set(ha) - set(hb)), sorted(set(hb) - set(ha))
        out.append(f"step_keys: {STEP_LOG}의 (epoch, step) 집합이 다르다 (A에만 {len(only_a)}곳 {only_a[:5]}, "
                   f"B에만 {len(only_b)}곳 {only_b[:5]})")
    for column in ("batch_clips_sha256", "specaug_sha256", "lr_scale"):
        va, vb = _step_values(run_dir_a, column), _step_values(run_dir_b, column)
        diff = sorted(k for k in set(va) & set(vb) if va[k] != vb[k])
        if diff:
            out.append(f"{column}: (epoch, step) {len(diff)}곳이 다르다 (예: {diff[:5]})")
    return out


__all__ = ["BEST_KEYS", "CKPT_FORMAT", "DATA_ERRORS", "IDENTITY_KEYS", "DataSources", "NonFiniteError", "RunError",
           "STEP_LOG_COLUMNS", "TIME_COLUMNS", "build_optimizer", "build_parser", "build_scheduler", "check_out_dir",
           "check_pair", "check_records", "check_resume_identity", "check_train_config", "compute_losses", "evaluate",
           "git_commit_info", "group_grad_norms", "init_hashes", "load_checkpoint", "lr_factor", "main",
           "pretrained_weights_record", "read_config", "resolve_commit", "resolve_runs_dir", "run", "schedule_steps",
           "state_sha256", "train_log_columns", "train_one_epoch", "truncate_records", "val_diagnostics"]

if __name__ == "__main__":
    sys.exit(main())
