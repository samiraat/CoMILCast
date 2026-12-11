"""
train.py — training / evaluation entry point for CoMILCast-CG
==============================================================

Paper references:
  * Methodology › "Training Objective and Evaluation" — the loss is the KL
    divergence D_KL(pi_{t+h} || pi_hat_{t+h}) (`IceForecastLossV2`, proportion
    branch; the paper configs use `label_mode: proportion`, so the presence /
    focal / MIL-aux branches of that class never run).
  * Experimental Evaluation › "Experimental Setup" and Supplementary App. B,
    Table 5 — AdamW (weight decay 1e-4), batch size 8, learning rate 1e-3 with
    cosine decay to 1e-6, at most 100 epochs, early stopping with patience 20 on
    validation MAE, fp16 mixed precision.
  * The checkpoint with the lowest validation MAE is the one evaluated on the
    test split (`results.json`), as in every table of the paper.

Usage
-----
    python train.py --config configs/seedhor_temporal_hist3_hor5_seed42.yaml
    python train.py --config configs/seedhor_temporal_hist3_hor5_seed42.yaml --mode evaluate \\
                    --checkpoint runs/.../best_model.pt
"""

from __future__ import annotations
import os, json, time, yaml, shutil, argparse, random, math
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from data import (
    SeaIceForecastDataset, RawSeaIceForecastDataset,
    get_collate_fn,
    make_split_by_method, load_split,
    get_active_channels, modality_tag,
    N_LABEL_DIMS, CLASS_NAMES,
)
from model import build_model_v2, FEAT_DIMS

try:
    from tqdm import tqdm
    HAS_TQDM = True
except ImportError:
    HAS_TQDM = False
##########################################################
"""
loss_v2.py — Enhanced loss for the V2 MIL forecast model.

Supports:
  - Class-weighted BCE (pos_weight) for the presence head.
  - Optional focal loss for very imbalanced classes.
  - MIL auxiliary loss on per-patch instance classifier (Diff 4).
  - Same proportion KL loss as the original.

Replaces IceForecastLoss in train.py.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def compute_pos_weight(loader, n_classes: int = 7) -> torch.Tensor:
    """
    Compute per-class pos_weight = (#negatives / #positives) on the training
    set.  Pass to nn.BCEWithLogitsLoss(pos_weight=...) to up-weight rare
    classes and stop the model from defaulting to 'absent' for everything.

    Fast path: for V2 datasets (RawSeaIceForecastDataset / SeaIceForecastDataset)
    we aggregate target-scene labels directly from each polygon's tiny
    label.json file via build_scene_labels — never invoking __getitem__,
    which would otherwise load every history scene's raw patches just to
    throw them away.  Falls back to dataset[i] for unknown dataset types.

    Usage:
        pos_w = compute_pos_weight(train_loader)
        criterion = IceForecastLossV2(label_mode='both',
                                      presence_pos_weight=pos_w.to(device))
    """
    pos = torch.zeros(n_classes)
    n   = 0
    dataset = loader.dataset

    # Fast path: skip patch loading entirely.
    # NOTE: this must import from `data` (the actual module name). It used to
    # say `from data_v2 import ...`, which always raised ImportError and sent
    # every run down the slow dataset[i] fallback — loading every raw patch
    # of the training set before epoch 1.
    try:
        from data import (
            build_scene_labels,
            RawSeaIceForecastDataset,
            SeaIceForecastDataset,
        )
        is_v2 = isinstance(dataset, (RawSeaIceForecastDataset, SeaIceForecastDataset))
    except Exception:
        is_v2 = False

    if is_v2:
        scene_index  = getattr(dataset, '_scene_index',  {})
        patch_counts = getattr(dataset, '_patch_counts', {})
        # SeaIceForecastDataset uses a custom feat filename for patch counts;
        # RawSeaIceForecastDataset doesn't (passes None below).
        feat_filename = getattr(dataset, 'feat_filename', None)
        for s in dataset.samples:
            tgt_poly_dirs = sorted(
                scene_index.get((s['region'], s['target_date']), []))
            _, presence, _ = build_scene_labels(
                tgt_poly_dirs, feat_filename, patch_counts)
            pos += torch.as_tensor(presence)
            n   += 1
    else:
        for i in range(len(dataset)):
            s    = dataset[i]
            pres = torch.as_tensor(s['presence'])
            pos += pres
            n   += 1

    pos = pos.clamp(min=1.)
    pos_weight = (n - pos) / pos
    return pos_weight


def compute_class_weights(loader, scheme: str = 'inv_proportion',
                          n_classes: int = 7) -> torch.Tensor:
    """
    Per-class weights for the compositional (KL) loss, to counter class
    imbalance in the composition target.  Returned vector is normalized to
    mean 1 so the overall KL scale (and thus proportion_weight) is unchanged;
    scheme='none' or a uniform result reproduces the unweighted KL exactly.

      inv_proportion : w_c = 1 / mean_fraction_c    (counters KL mass-domination
                       by Water / dominant ice — recommended for a simplex target)
      inv_frequency   : w_c = n / #scenes-with-class-c  (occurrence-based)

    Uses the same fast label.json path as compute_pos_weight (no patch loading).
    """
    prop_sum = torch.zeros(n_classes)
    pres_cnt = torch.zeros(n_classes)
    n = 0
    dataset = loader.dataset

    try:
        from data import (
            build_scene_labels,
            RawSeaIceForecastDataset,
            SeaIceForecastDataset,
        )
        is_v2 = isinstance(dataset, (RawSeaIceForecastDataset, SeaIceForecastDataset))
    except Exception:
        is_v2 = False

    if is_v2:
        scene_index   = getattr(dataset, '_scene_index',  {})
        patch_counts  = getattr(dataset, '_patch_counts', {})
        feat_filename = getattr(dataset, 'feat_filename', None)
        for s in dataset.samples:
            tgt_poly_dirs = sorted(
                scene_index.get((s['region'], s['target_date']), []))
            proportion, presence, _ = build_scene_labels(
                tgt_poly_dirs, feat_filename, patch_counts)
            prop_sum += torch.as_tensor(proportion)
            pres_cnt += torch.as_tensor(presence)
            n += 1
    else:
        for i in range(len(dataset)):
            s = dataset[i]
            prop_sum += torch.as_tensor(s['proportion'])
            pres_cnt += torch.as_tensor(s['presence'])
            n += 1

    n = max(n, 1)
    if scheme == 'inv_frequency':
        w = n / pres_cnt.clamp(min=1.)
    else:  # inv_proportion (default)
        mean_prop = (prop_sum / n).clamp(min=1e-6)
        w = 1.0 / mean_prop
    # normalize to mean 1 → preserves overall loss scale (w≡1 ⇒ unweighted KL)
    w = w / w.mean().clamp(min=1e-8)
    return w


class FocalBCEWithLogits(nn.Module):
    """
    Multi-label focal loss with optional pos_weight.  Drop-in replacement for
    BCEWithLogitsLoss when classes are very imbalanced.
        FL(p_t) = α (1 - p_t)^γ * BCE
    """
    def __init__(self, gamma: float = 2.0, alpha: float = 0.25,
                 pos_weight: torch.Tensor | None = None,
                 reduction: str = 'mean'):
        super().__init__()
        self.gamma     = gamma
        self.alpha     = alpha
        self.reduction = reduction
        self.register_buffer('pos_weight', pos_weight if pos_weight is not None
                             else None)

    def forward(self, logits, target):
        bce = F.binary_cross_entropy_with_logits(
            logits, target, pos_weight=self.pos_weight, reduction='none')
        prob = torch.sigmoid(logits)
        p_t  = prob * target + (1 - prob) * (1 - target)
        focal_w = (1 - p_t) ** self.gamma
        alpha_w = self.alpha * target + (1 - self.alpha) * (1 - target)
        loss = alpha_w * focal_w * bce
        if self.reduction == 'mean':
            return loss.mean()
        if self.reduction == 'sum':
            return loss.sum()
        return loss


class IceForecastLossV2(nn.Module):
    """
    Combined loss for the V2 model.

    label_mode = 'presence' | 'proportion' | 'both'

    Presence branch:
        BCE (or focal) on out['presence_logits']  vs  batch['presence']
      + MIL aux: BCE on out['mil_aux_logits']     vs  batch['presence']
        (max-pooled patch logits from the instance classifier)

    Proportion branch:
        KL(softmax(out['proportion_logits']),  batch['proportion'])

    Paper: only the proportion branch is used (Methodology › "Training
    Objective and Evaluation", L_prop = D_KL(pi_{t+h} || pi_hat_{t+h})).
    """

    def __init__(self,
                 label_mode: str   = 'both',
                 proportion_weight: float = 1.0,
                 presence_weight:   float = 1.0,
                 mil_aux_weight:    float = 0.3,
                 presence_pos_weight: torch.Tensor | None = None,
                 use_focal:         bool  = False,
                 focal_gamma:       float = 2.0,
                 focal_alpha:       float = 0.25,
                 class_weights:     torch.Tensor | None = None):
        super().__init__()
        self.label_mode = label_mode
        self.prop_w     = proportion_weight
        self.pres_w     = presence_weight
        self.aux_w      = mil_aux_weight
        # Per-class weights for the KL (composition) loss; None ⇒ unweighted.
        self.register_buffer('class_weights',
                             class_weights if class_weights is not None else None)

        self.kl  = nn.KLDivLoss(reduction='batchmean')

        # Presence (and aux) loss: BCE with optional pos_weight, or focal.
        if use_focal:
            self.bce = FocalBCEWithLogits(gamma=focal_gamma, alpha=focal_alpha,
                                          pos_weight=presence_pos_weight)
        else:
            self.bce = nn.BCEWithLogitsLoss(pos_weight=presence_pos_weight)

    def forward(self, out: dict, batch: dict) -> tuple[torch.Tensor | None, dict]:
        device = next(iter(out.values())).device
        losses = {}
        total  = torch.zeros(1, device=device)
        # Track whether ANY finite term was actually accumulated. If not (every
        # active term came back NaN/Inf), `total` stays a graph-less constant;
        # returning it would make backward() raise "element 0 ... does not
        # require grad". We return None instead and let the caller skip the step.
        has_term = False

        # ── Proportion (KL) ───────────────────────────────────────────────────
        # Computed in fp32 with autocast DISABLED: log_softmax + KLDiv are the
        # numerically fragile ops here — under fp16 AMP a peaked composition
        # drives log(≈0) → NaN, which the model's nan_to_num guards then masked,
        # silently poisoning the weights (the region-split divergence). fp32
        # keeps the KL term finite so training stays alive.
        if 'proportion_logits' in out:
            prop_tgt = batch['proportion'].to(device)
            with torch.autocast('cuda', enabled=False):
                log_p = F.log_softmax(out['proportion_logits'].float(), dim=-1)
                if self.class_weights is not None:
                    # Weighted KL(target||pred): batchmean of per-class KL scaled
                    # by w_c.  Equals nn.KLDivLoss(batchmean) when w≡1.
                    w  = self.class_weights.to(log_p.dtype)
                    t  = prop_tgt.float().clamp_min(1e-8)
                    kl = (w * t * (t.log() - log_p)).sum(dim=1).mean()
                else:
                    kl = self.kl(log_p, prop_tgt.float())
            if torch.isfinite(kl):
                total = total + self.prop_w * kl
                has_term = True
            losses['loss_proportion'] = kl.item()

        # ── Presence (BCE or focal) ───────────────────────────────────────────
        if 'presence_logits' in out:
            pres_tgt = batch['presence'].to(device)
            bce      = self.bce(out['presence_logits'], pres_tgt)
            if torch.isfinite(bce):
                total = total + self.pres_w * bce
                has_term = True
            losses['loss_presence'] = bce.item()

            # ── MIL auxiliary loss (Diff 4) ───────────────────────────────────
            # Use the LAST input scene's patch logits as a proxy bag label.
            # The target presence corresponds to the FORECAST (target) scene,
            # but at typical horizons (1-3 days) sea-ice composition rarely
            # changes much, so this is a reasonable proxy.  For best results,
            # extend data.py to return per-scene presence labels and apply
            # this loss across the whole input sequence.
            if 'mil_aux_logits' in out and self.aux_w > 0:
                aux = self.bce(out['mil_aux_logits'], pres_tgt)
                if torch.isfinite(aux):
                    total = total + self.aux_w * aux
                    has_term = True
                losses['loss_mil_aux'] = aux.item()

        losses['loss_total'] = total.item()
        return (total.squeeze() if has_term else None), losses

# ═════════════════════════════════════════════════════════════════════════════
# Reproducibility utilities (inlined from V1 train.py)
# ═════════════════════════════════════════════════════════════════════════════

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    # cuDNN autotune ON: with chunked backbone forward the input shape is
    # fixed (chunk_size, in_chans, 64, 64), so cuDNN finds the optimal
    # kernel once and reuses it.  Determinism is sacrificed; flip these
    # back to (False, True) if you need bit-exact reproducibility.
    torch.backends.cudnn.benchmark    = True
    torch.backends.cudnn.deterministic = False


def seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % (2 ** 32)
    random.seed(worker_seed)
    np.random.seed(worker_seed)


def make_loader_generator(seed: int) -> torch.Generator:
    g = torch.Generator()
    g.manual_seed(seed)
    return g


# ═════════════════════════════════════════════════════════════════════════════
# Config / output / logging utilities
# ═════════════════════════════════════════════════════════════════════════════

def load_config(config_path: str, overrides: dict | None = None) -> dict:
    with open(config_path) as f:
        cfg = yaml.safe_load(f)
    flat: dict = {}
    flat.update(cfg.get('paths',    {}))
    flat.update(cfg.get('training', {}))
    flat['model_cfg']      = cfg.get('model', {})
    flat['modalities_cfg'] = cfg.get('modalities', {})
    flat['_raw_cfg']       = cfg
    run_cfg = cfg.get('run', {})
    flat['run_mode']       = run_cfg.get('mode',           'train').lower()
    flat['checkpoint']     = run_cfg.get('checkpoint',     None)
    flat['eval_split']     = run_cfg.get('eval_split',     'test')
    flat['eval_threshold'] = run_cfg.get('eval_threshold', 0.5)
    flat['split_method']   = cfg.get('training', {}).get('split_method', 'region')
    flat['split_policy']   = cfg.get('training', {}).get('split_policy', 'auto')
    # Horizon counts ICE CHARTS (steps), not days. Accept the new key
    # 'horizon_steps'; fall back to the legacy 'horizon_days' value, which is
    # now ALSO interpreted as charts ahead (chart cadence ≈ 12 d for NIC).
    flat['horizon_steps']  = flat.get('horizon_steps',
                                      flat.get('horizon_days', 1))
    if overrides:
        for k, v in overrides.items():
            if v is not None:
                flat[k] = v
    return flat


def setup_output_dir(base: str, run_name: str) -> dict:
    ts      = datetime.now().strftime('%Y%m%d_%H%M%S')
    run_dir = os.path.abspath(os.path.join(base, f'{run_name}_{ts}'))
    os.makedirs(run_dir, exist_ok=True)
    return {'run_dir':    run_dir,
            'best_model': os.path.join(run_dir, 'best_model.pt'),
            'last_model': os.path.join(run_dir, 'last_model.pt'),
            'results':    os.path.join(run_dir, 'results.json'),
            'train_log':  os.path.join(run_dir, 'train_log.jsonl'),
            'cfg_copy':   os.path.join(run_dir, 'config.yaml')}


def log_epoch(p: str, epoch: int, tm: dict, vm: dict, lr: float, ela: float):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, 'a') as f:
        f.write(json.dumps({
            'epoch': epoch, 'lr': round(lr, 8), 'elapsed_s': round(ela, 1),
            'train': {k: round(float(v), 6) for k, v in tm.items()},
            'val':   {k: round(float(v), 6) for k, v in vm.items()},
        }) + '\n')


def save_results(path: str, best: dict, config: dict, raw_cfg: dict):
    with open(path, 'w') as f:
        json.dump({'timestamp': datetime.now().isoformat(),
                   'best_epoch': best.get('epoch', -1), 'best_val': best,
                   'training': {k: v for k, v in config.items()
                                if not isinstance(v, dict) and k != '_raw_cfg'},
                   'config_yaml': raw_cfg}, f, indent=2)


# ═════════════════════════════════════════════════════════════════════════════
# Forward routing
# ═════════════════════════════════════════════════════════════════════════════

def forward_v2(model, batch):
    """Route batch to model based on which keys it contains."""
    # label_hist (B,T,7) is present only for the label-as-history variant; it is
    # None for the SAR-only base, and the model ignores it when disabled.
    label_hist = batch.get('label_hist')
    geo_time   = batch.get('geo_time')   # None unless the geo/time ablation is on
    if 'patches_list' in batch:
        return model(patches_list=batch['patches_list'],
                     lengths=batch['lengths'],
                     deltas=batch['deltas'],
                     n_polys=batch['n_polys'],
                     label_hist=label_hist,
                     geo_time=geo_time)
    return model(features_list=batch['features_list'],
                 lengths=batch['lengths'],
                 n_polys=batch['n_polys'],
                 deltas=batch['deltas'],
                 label_hist=label_hist,
                 geo_time=geo_time)


# ═════════════════════════════════════════════════════════════════════════════
# Metrics
# ═════════════════════════════════════════════════════════════════════════════

def compute_metrics(all_out: list[dict], all_batch: list[dict]) -> dict:
    metrics: dict[str, float] = {}

    if not all_out:
        return metrics

    if 'proportion_logits' in all_out[0] or 'proportion' in all_out[0]:
        if 'proportion' in all_out[0]:
            pred = torch.cat([o['proportion'] for o in all_out])
        else:
            pred = F.softmax(torch.cat([o['proportion_logits'] for o in all_out]), -1)
        target = torch.cat([b['proportion'] for b in all_batch])
        metrics['acc_proportion'] = (pred.argmax(-1) == target.argmax(-1)
                                     ).float().mean().item()
        metrics['mae_proportion'] = (pred - target).abs().mean().item()
        metrics['rmse_proportion'] = torch.sqrt(
            ((pred - target) ** 2).mean()).item()
        metrics['kl_proportion'] = F.kl_div(
            pred.clamp(min=1e-12).log(), target, reduction='batchmean').item()

    if 'presence_logits' in all_out[0]:
        logits  = torch.cat([o['presence_logits'] for o in all_out])
        target  = torch.cat([b['presence']         for b in all_batch])
        pred_b  = (torch.sigmoid(logits) > 0.5).float()

        tp = (pred_b * target).sum(0)
        fp = (pred_b * (1 - target)).sum(0)
        fn = ((1 - pred_b) * target).sum(0)

        p   = tp / (tp + fp + 1e-8)
        r   = tp / (tp + fn + 1e-8)
        f1  = 2 * p * r / (p + r + 1e-8)
        sup = target.sum(0)
        w   = sup / (sup.sum() + 1e-8)

        metrics['f1_presence_macro']    = f1.mean().item()
        metrics['f1_presence_weighted'] = (f1 * w).sum().item()
        metrics['acc_presence_exact']   = (pred_b == target).all(dim=-1).float().mean().item()
        metrics['hamming']              = (pred_b != target).float().mean().item()
        inter = (pred_b * target).sum(1)
        union = (pred_b + target).clamp(max=1).sum(1)
        metrics['jaccard']  = (inter / (union + 1e-8)).mean().item()

    return metrics


# ═════════════════════════════════════════════════════════════════════════════
# Train / eval epochs (with AMP + grad accumulation)
# ═════════════════════════════════════════════════════════════════════════════

def _bar(loader, desc):
    if HAS_TQDM:
        return tqdm(loader, desc=desc, leave=False, dynamic_ncols=True,
                    bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} '
                               '[{elapsed}<{remaining}] {postfix}')
    return loader


def _count_patches(batch) -> int:
    """Total raw patches in a batch (0 for precomputed-feature batches)."""
    pl = batch.get('patches_list')
    if pl is None:
        return 0
    n = 0
    for scenes in pl:
        for polys in scenes:
            for p in polys:
                n += int(p.shape[0])
    return n


# Keys we keep from each batch for end-of-epoch metrics. Deliberately EXCLUDES
# 'patches_list' / 'features_list' so we don't pin every raw patch tensor in
# CPU RAM for the whole epoch (that grew unboundedly and slowed things down).
_METRIC_BATCH_KEYS = ('proportion', 'presence')
# Likewise keep only the small head outputs, not 'scene_embeds' (B×T×C×D).
_METRIC_OUT_KEYS = ('proportion', 'proportion_logits', 'presence_logits')

# Global grad-norm clip. Without this an fp16 step could explode and poison the
# weights before the next batch (see the region-split divergence); clipping caps
# the update so a single bad batch can't derail the run.
MAX_GRAD_NORM = 5.0


def train_one_epoch(model, loader, optimizer, criterion, device, desc,
                    scaler=None, grad_accum_steps: int = 1):
    model.train()
    total_loss = 0.; n_ok = 0
    all_out, all_batch = [], []

    optimizer.zero_grad(set_to_none=True)
    step_in_accum = 0

    use_tqdm = HAS_TQDM
    bar = _bar(loader, desc)
    t_step = time.time()

    for i, batch in enumerate(bar):
        npatch = _count_patches(batch)
        if scaler is not None:
            with torch.amp.autocast('cuda', dtype=torch.float16):
                out  = forward_v2(model, batch)
                loss, _ = criterion(out, batch)
            # loss is None when no finite term accumulated this batch; also guard
            # against a non-finite value slipping through. Skip → no backward.
            if loss is None or not torch.isfinite(loss):
                continue
            scaler.scale(loss / grad_accum_steps).backward()
            step_in_accum += 1
            if step_in_accum >= grad_accum_steps:
                # Unscale before clipping so the norm is measured on the true
                # (unscaled) gradients, then clip and step.
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                step_in_accum = 0
        else:
            out  = forward_v2(model, batch)
            loss, _ = criterion(out, batch)
            if loss is None or not torch.isfinite(loss):
                continue
            (loss / grad_accum_steps).backward()
            step_in_accum += 1
            if step_in_accum >= grad_accum_steps:
                torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                step_in_accum = 0

        total_loss += loss.item(); n_ok += 1

        # Heartbeat: with all patches + trainable backbone a single step can
        # take minutes; emit per-step timing + patch count so the session is
        # never silent (silent sessions are what triggered the SSH timeout).
        dt = time.time() - t_step; t_step = time.time()
        if use_tqdm:
            bar.set_postfix_str(f"loss={loss.item():.4f} patches={npatch} {dt:.1f}s/it")
        else:
            print(f"    step {i+1} | loss={loss.item():.4f} | "
                  f"patches={npatch} | {dt:.1f}s", flush=True)

        all_out.append({k: out[k].detach().cpu() for k in _METRIC_OUT_KEYS
                        if k in out})
        all_batch.append({k: batch[k].detach().cpu()
                          if isinstance(batch[k], torch.Tensor) else batch[k]
                          for k in _METRIC_BATCH_KEYS if k in batch})

    if step_in_accum > 0:
        if scaler is not None:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
            scaler.step(optimizer); scaler.update()
        else:
            torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
            optimizer.step()
        optimizer.zero_grad(set_to_none=True)

    metrics = compute_metrics(all_out, all_batch)
    metrics['loss'] = total_loss / max(n_ok, 1)
    return metrics


@torch.no_grad()
def eval_epoch(model, loader, criterion, device, desc, use_amp: bool = False):
    model.eval()
    total_loss = 0.; n_ok = 0
    all_out, all_batch = [], []
    for batch in _bar(loader, desc):
        if use_amp:
            with torch.amp.autocast('cuda', dtype=torch.float16):
                out = forward_v2(model, batch)
                loss, _ = criterion(out, batch)
        else:
            out = forward_v2(model, batch)
            loss, _ = criterion(out, batch)
        if loss is None or not torch.isfinite(loss):
            continue
        total_loss += loss.item(); n_ok += 1
        all_out.append({k: out[k].detach().cpu() for k in _METRIC_OUT_KEYS
                        if k in out})
        all_batch.append({k: batch[k].detach().cpu()
                          if isinstance(batch[k], torch.Tensor) else batch[k]
                          for k in _METRIC_BATCH_KEYS if k in batch})
    metrics = compute_metrics(all_out, all_batch)
    metrics['loss'] = total_loss / max(n_ok, 1)
    return metrics


# ═════════════════════════════════════════════════════════════════════════════
# Evaluation table & helpers
# ═════════════════════════════════════════════════════════════════════════════

EVAL_CLASS_NAMES = CLASS_NAMES


@torch.no_grad()
def _eval_run_inference(model, loader, device):
    model.eval()
    all_out, all_batch = [], []
    for batch in loader:
        out = forward_v2(model, batch)
        all_out.append({k: v.cpu() for k, v in out.items()
                        if k.endswith('_logits') or k == 'proportion'})
        all_batch.append({k: batch[k] for k in ('proportion', 'presence')})
    return all_out, all_batch


def _eval_presence_metrics(all_out, all_batch, threshold=0.5):
    logits = torch.cat([o['presence_logits'] for o in all_out])
    target = torch.cat([b['presence']         for b in all_batch])
    pred   = (torch.sigmoid(logits) > threshold).float()

    tp = (pred * target).sum(0)
    fp = (pred * (1 - target)).sum(0)
    fn = ((1 - pred) * target).sum(0)
    tn = ((1 - pred) * (1 - target)).sum(0)

    prec = tp / (tp + fp + 1e-8)
    rec  = tp / (tp + fn + 1e-8)
    f1   = 2 * prec * rec / (prec + rec + 1e-8)
    spec = tn / (tn + fp + 1e-8)
    sup  = target.sum(0).long()

    mask       = sup > 0
    macro_prec = prec[mask].mean().item() if mask.any() else 0.0
    macro_rec  = rec[mask].mean().item()  if mask.any() else 0.0
    macro_f1   = f1[mask].mean().item()   if mask.any() else 0.0
    macro_spec = spec[mask].mean().item() if mask.any() else 0.0

    w           = sup.float() / (sup.float().sum() + 1e-8)
    weighted_f1 = (f1 * w).sum().item()

    tp_sum = tp.sum(); fp_sum = fp.sum(); fn_sum = fn.sum()
    micro_prec = (tp_sum / (tp_sum + fp_sum + 1e-8)).item()
    micro_rec  = (tp_sum / (tp_sum + fn_sum + 1e-8)).item()
    micro_f1   = (2 * micro_prec * micro_rec / (micro_prec + micro_rec + 1e-8))

    exact_acc = (pred == target).all(dim=-1).float().mean().item()
    hamming   = (pred != target).float().mean().item()
    inter     = (pred * target).sum(1)
    union     = (pred + target).clamp(max=1).sum(1)
    jaccard   = (inter / (union + 1e-8)).mean().item()
    pred_card = pred.sum(1).mean().item()
    true_card = target.sum(1).mean().item()

    return dict(f1=f1, prec=prec, rec=rec, spec=spec, sup=sup,
                macro_f1=macro_f1, macro_prec=macro_prec, macro_rec=macro_rec,
                macro_spec=macro_spec, weighted_f1=weighted_f1,
                micro_f1=micro_f1, micro_prec=micro_prec, micro_rec=micro_rec,
                exact_acc=exact_acc, hamming=hamming, jaccard=jaccard,
                pred_card=pred_card, true_card=true_card)


def _clr(p: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Centered log-ratio transform of a composition (rows sum to 1).

    CLR(p)_i = log(p_i) - mean_j log(p_j), after a small additive
    zero-replacement (eps) followed by renormalization. This maps the
    simplex to real space so ordinary Euclidean distances behave like
    Aitchison distances on the original composition.
    """
    p = p.clamp(min=0)
    p = p + eps
    p = p / p.sum(dim=-1, keepdim=True)
    logp = torch.log(p)
    return logp - logp.mean(dim=-1, keepdim=True)


def _aitchison_distance(pred: torch.Tensor, tgt: torch.Tensor,
                        eps: float = 1e-6) -> torch.Tensor:
    """Per-sample Aitchison distance = Euclidean distance in CLR space."""
    d = _clr(pred, eps) - _clr(tgt, eps)
    return torch.sqrt((d * d).sum(dim=-1))


def _jsd(pred: torch.Tensor, tgt: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Per-sample Jensen-Shannon divergence (base-2, symmetric, bounded)."""
    p = pred.clamp(min=eps); p = p / p.sum(-1, keepdim=True)
    q = tgt.clamp(min=eps);  q = q / q.sum(-1, keepdim=True)
    m = 0.5 * (p + q)
    kl_pm = (p * (p.log() - m.log())).sum(-1)
    kl_qm = (q * (q.log() - m.log())).sum(-1)
    return 0.5 * (kl_pm + kl_qm) / math.log(2.0)


def _tvd(pred: torch.Tensor, tgt: torch.Tensor) -> torch.Tensor:
    """Per-sample total-variation distance = ½·L1. In [0, 1]; directly
    interpretable as the max probability mass assigned differently."""
    return 0.5 * (pred - tgt).abs().sum(-1)


def _hellinger(pred: torch.Tensor, tgt: torch.Tensor) -> torch.Tensor:
    """Per-sample Hellinger distance, in [0, 1]. Symmetric and well-defined
    at zeros — useful here because water or total-ice is often exactly 0."""
    p = pred.clamp(min=0); q = tgt.clamp(min=0)
    return (0.5 * (p.sqrt() - q.sqrt()).pow(2).sum(-1)).sqrt()


def _proportion_to_pred(all_out) -> torch.Tensor:
    """Recover predicted compositions, preferring the model's softmaxed
    `proportion` output, else softmax(proportion_logits)."""
    if 'proportion' in all_out[0]:
        return torch.cat([o['proportion'] for o in all_out])
    logits = torch.cat([o['proportion_logits'] for o in all_out])
    return F.softmax(logits, dim=-1)


def _eval_proportion_metrics(all_out, all_batch, presence_threshold: float = 0.1):
    """Compositional time-series forecast metrics for the single proportion head.

    Reports four families:
      1. Per-element regression : MAE, RMSE (mean over classes & samples) +
         per-class MAE.
      2. Distributional         : KL(pred||tgt) and symmetric JSD.
      3. Compositional          : Aitchison distance (CLR-space Euclidean),
         the standard error metric for compositional data.
      4. Implied presence@τ     : threshold both pred and target proportions
         at τ (default 0.1) and score multi-label F1 — this is the presence
         the single head "implies", scored against the threshold-derived
         target presence.
    """
    pred = _proportion_to_pred(all_out)                       # (N, C)  sums→1
    tgt  = torch.cat([b['proportion'] for b in all_batch])    # (N, C)  sums→1
    N, C = pred.shape

    # ── 1. Per-element regression ────────────────────────────────────────────
    abs_err = (pred - tgt).abs()
    mae      = abs_err.mean().item()
    rmse     = torch.sqrt(((pred - tgt) ** 2).mean()).item()
    per_cls_mae = abs_err.mean(dim=0)                         # (C,)
    # Normalized macro MAE: each class's MAE relative to its mean proportion,
    # averaged EQUALLY across classes → rare (small-mass) classes count as much
    # as Water / dominant ice.  Differs from overall 'mae' (mass-weighted); a
    # naive mean(per_cls_mae) would just equal 'mae' for a dense simplex target.
    mean_tgt   = tgt.mean(dim=0).clamp(min=1e-6)              # (C,) class prior
    macro_mae  = (per_cls_mae / mean_tgt).mean().item()

    # Per-class R² (variance explained per ice class across samples)
    ss_res = ((pred - tgt) ** 2).sum(dim=0)
    ss_tot = ((tgt - tgt.mean(dim=0, keepdim=True)) ** 2).sum(dim=0)
    r2_per_cls = 1.0 - ss_res / (ss_tot + 1e-8)
    r2 = r2_per_cls.mean().item()

    # ── 2. Distributional divergences ────────────────────────────────────────
    log_pred = (pred.clamp(min=1e-12)).log()
    kl   = F.kl_div(log_pred, tgt, reduction='batchmean').item()
    jsd  = _jsd(pred, tgt).mean().item()
    tvd  = _tvd(pred, tgt).mean().item()
    hell = _hellinger(pred, tgt).mean().item()

    # ── 3. Compositional (Aitchison) ─────────────────────────────────────────
    aitch = _aitchison_distance(pred, tgt).mean().item()

    # ── 4. Implied presence @ threshold ──────────────────────────────────────
    pred_pres = (pred > presence_threshold).float()
    tgt_pres  = (tgt  > presence_threshold).float()
    tp = (pred_pres * tgt_pres).sum(0)
    fp = (pred_pres * (1 - tgt_pres)).sum(0)
    fn = ((1 - pred_pres) * tgt_pres).sum(0)
    prec = tp / (tp + fp + 1e-8)
    rec  = tp / (tp + fn + 1e-8)
    f1   = 2 * prec * rec / (prec + rec + 1e-8)
    sup  = tgt_pres.sum(0)
    mask = sup > 0
    macro_f1 = f1[mask].mean().item() if mask.any() else 0.0
    w        = sup / (sup.sum() + 1e-8)
    weighted_f1 = (f1 * w).sum().item()
    tp_s, fp_s, fn_s = tp.sum(), fp.sum(), fn.sum()
    micro_p = (tp_s / (tp_s + fp_s + 1e-8))
    micro_r = (tp_s / (tp_s + fn_s + 1e-8))
    micro_f1 = (2 * micro_p * micro_r / (micro_p + micro_r + 1e-8)).item()

    # Dominant-class top-1 (sanity / continuity with the old metric).
    top1 = (pred.argmax(-1) == tgt.argmax(-1)).float().mean().item()

    return {
        'mae':              round(mae,  6),
        'macro_mae':        round(macro_mae, 6),
        'rmse':             round(rmse, 6),
        'r2':               round(r2,   6),
        'kl_div':           round(kl,   6),
        'jsd':              round(jsd,  6),
        'tvd':              round(tvd,  6),
        'hellinger':        round(hell, 6),
        'aitchison':        round(aitch, 6),
        'top1_acc':         round(top1, 6),
        'presence_threshold': presence_threshold,
        'presence_macro_f1':    round(macro_f1, 6),
        'presence_weighted_f1': round(weighted_f1, 6),
        'presence_micro_f1':    round(micro_f1, 6),
        'per_class_mae': {EVAL_CLASS_NAMES[i]: round(float(per_cls_mae[i]), 6)
                          for i in range(C)},
        'per_class_presence_f1': {EVAL_CLASS_NAMES[i]: round(float(f1[i]), 6)
                                  for i in range(C)},
        'per_class_support': {EVAL_CLASS_NAMES[i]: int(sup[i])
                              for i in range(C)},
    }


def print_proportion_table(pm, split, horizon, checkpoint, best_epoch=None):
    sep = '─' * 74
    print(f"\n{sep}")
    print(f"  COMPOSITIONAL FORECAST EVAL  —  split={split}  horizon={horizon} chart(s)"
          + (f"  epoch {best_epoch}" if best_epoch is not None else ""))
    print(f"  checkpoint : {checkpoint}")
    print(sep)
    print(f"  Per-element     :  MAE={pm['mae']:.4f}   RMSE={pm['rmse']:.4f}"
          f"   R²={pm.get('r2', 0):.4f}")
    print(f"  Distributional  :  KL={pm['kl_div']:.4f}   JSD={pm['jsd']:.4f}"
          f"   TVD={pm.get('tvd', 0):.4f}   Hellinger={pm.get('hellinger', 0):.4f}")
    print(f"  Compositional   :  Aitchison={pm['aitchison']:.4f}")
    print(f"  Dominant top-1  :  {pm['top1_acc']:.4f}")
    print(f"  Implied presence @ τ={pm['presence_threshold']}:  "
          f"macro-F1={pm['presence_macro_f1']:.3f}  "
          f"micro-F1={pm['presence_micro_f1']:.3f}  "
          f"weighted-F1={pm['presence_weighted_f1']:.3f}")
    print(sep)
    col_w = max(len(n) for n in EVAL_CLASS_NAMES) + 2
    print(f"  {'Class':<{col_w}}{'MAE':>8}  {'Pres-F1':>8}  {'Support':>8}")
    print(f"  {'─'*col_w}{'─'*8}  {'─'*8}  {'─'*8}")
    for name in EVAL_CLASS_NAMES:
        print(f"  {name:<{col_w}}{pm['per_class_mae'][name]:>8.4f}  "
              f"{pm['per_class_presence_f1'][name]:>8.3f}  "
              f"{pm['per_class_support'][name]:>8d}")
    print(f"{sep}\n")


def print_presence_table(m, split, horizon, checkpoint, best_epoch=None):
    sep = '─' * 74
    hdr = (f"\n{sep}\n"
           f"  EVALUATION  —  split={split}  horizon={horizon} chart(s)"
           + (f"  epoch {best_epoch}" if best_epoch is not None else "") +
           f"\n  checkpoint : {checkpoint}"
           f"\n{sep}")
    print(hdr)

    col_w = max(len(n) for n in EVAL_CLASS_NAMES) + 2
    print(f"  {'Class':<{col_w}}{'F1':>7}  {'Prec':>7}  {'Recall':>7}  "
          f"{'Spec':>7}  {'Support':>7}")
    print(f"  {'─'*col_w}{'─'*7}  {'─'*7}  {'─'*7}  {'─'*7}  {'─'*7}")

    for i, name in enumerate(EVAL_CLASS_NAMES):
        print(f"  {name:<{col_w}}{m['f1'][i].item():>7.3f}  "
              f"{m['prec'][i].item():>7.3f}  "
              f"{m['rec'][i].item():>7.3f}  "
              f"{m['spec'][i].item():>7.3f}  "
              f"{m['sup'][i].item():>7d}")

    print(f"  {'─'*col_w}{'─'*7}  {'─'*7}  {'─'*7}  {'─'*7}  {'─'*7}")
    print(f"  {'Macro avg':<{col_w}}{m['macro_f1']:>7.3f}  "
          f"{m['macro_prec']:>7.3f}  {m['macro_rec']:>7.3f}  {m['macro_spec']:>7.3f}")
    print(f"  {'Weighted F1':<{col_w}}{m['weighted_f1']:>7.3f}")
    print(f"  {'Micro avg':<{col_w}}{m['micro_f1']:>7.3f}  "
          f"{m['micro_prec']:>7.3f}  {m['micro_rec']:>7.3f}")
    print(sep)
    print(f"  Exact-match accuracy : {m['exact_acc']:.4f}")
    print(f"  Hamming loss         : {m['hamming']:.4f}")
    print(f"  Jaccard (IoU)        : {m['jaccard']:.4f}")
    print(f"  Label cardinality    : true={m['true_card']:.2f}  "
          f"pred={m['pred_card']:.2f}")
    print(f"{sep}\n")


def run_evaluation(config, checkpoint, split='test', threshold=0.5,
                   best_epoch=None, results_path=None, output_dir=None):
    model_cfg     = config.get('model_cfg', {})
    mods_cfg      = config.get('modalities_cfg', {})
    raw_cfg       = config.get('_raw_cfg', {})
    mil_mode      = model_cfg.get('mil_mode',  'flat').lower()
    label_mode    = model_cfg.get('label_mode','presence').lower()
    backbone_mode = model_cfg.get('backbone_mode', 'precomputed').lower()
    patch_dir     = config['patch_dir']
    backbone      = model_cfg.get('patch_encoder', {}).get('backbone', 'resnet50')
    # feat_dim: explicit model.feat_dim wins (needed for swapped backbones whose
    # pooled dim isn't in FEAT_DIMS, e.g. efficientnet_v2_s=1280, swin_t=768).
    feat_dim      = model_cfg.get('feat_dim') or FEAT_DIMS.get(backbone, 2048)
    feat_tag      = model_cfg.get('feat_tag', '')
    mod_tag       = modality_tag(mods_cfg)   # enabled channels → filename suffix
    batch_size    = config.get('batch_size', 32)
    horizon       = config.get('horizon_steps', config.get('horizon_days', 1))
    _dev_str      = config.get('device', 'cuda' if torch.cuda.is_available() else 'cpu')
    device        = torch.device(_dev_str)

    agencies = raw_cfg.get('filter', {}).get('agencies', None)
    try:
        split_doc = load_split(patch_dir, split, agencies=agencies,
                               method=config.get('split_method', 'region'),
                               suffix=config.get('split_dir_suffix', ''))
        samples   = split_doc['samples']
        print(f"  Loaded split: {len(samples)} samples")
    except FileNotFoundError:
        splits = make_split_by_method(
            method        = config.get('split_method', 'region'),
            patch_dir     = patch_dir,
            horizon_steps = horizon,
            train_frac    = config.get('train_frac',   0.70),
            val_frac      = config.get('val_frac',     0.15),
            test_frac     = config.get('test_frac',    0.15),
            seed          = config.get('split_seed',   42),
            history_len   = config.get('history_len',  None),
            agencies      = agencies,
            max_gap_days  = config.get('max_gap_days', None),
            suffix        = config.get('split_dir_suffix', ''),
        )
        samples = splits[split]

    if not samples:
        print(f"\n  [WARN] No samples in '{split}' — skipping evaluation.")
        return

    # Build dataset/loader matching training pipeline
    if backbone_mode in ('trainable', 'cached_stem'):
        active_channels = get_active_channels(mods_cfg)
        norm_mode = raw_cfg.get('normalization', {}).get('mode', 'agency')
        pres_thr  = raw_cfg.get('loss', {}).get('presence_threshold', 0.1)
        ds = RawSeaIceForecastDataset(
            samples, patch_dir, active_channels,
            agencies=agencies, norm_mode=norm_mode,
            presence_threshold=pres_thr,
            feature_mode='feat3' if backbone_mode == 'cached_stem' else 'raw',
            scene_cache_size=int(config.get('scene_cache_size', 8)))
    else:
        pres_thr = raw_cfg.get('loss', {}).get('presence_threshold', 0.1)
        drop_bergy = bool(raw_cfg.get('data', {}).get('drop_bergy', False))
        ds = SeaIceForecastDataset(samples, patch_dir, feat_dim, agencies=agencies,
                                   presence_threshold=pres_thr, feat_tag=feat_tag,
                                   modality=mod_tag, drop_bergy=drop_bergy)

    loader = DataLoader(ds, batch_size=batch_size, shuffle=False,
                        collate_fn=get_collate_fn(mil_mode, backbone_mode),
                        num_workers=config.get('num_workers', 4),
                        pin_memory=device.type == 'cuda',
                        worker_init_fn=seed_worker)

    # Auto-compute in_chans for trainable mode (cached_stem ignores in_chans)
    if backbone_mode == 'trainable':
        pe_cfg = model_cfg.setdefault('patch_encoder', {})
        if pe_cfg.get('in_chans') in (None, 'auto'):
            pe_cfg['in_chans'] = len(get_active_channels(mods_cfg))

    model = build_model_v2(model_cfg).to(device)
    model.load_state_dict(torch.load(checkpoint, map_location=device))
    print(f"  Loaded checkpoint: {checkpoint}")

    all_out, all_batch = _eval_run_inference(model, loader, device)

    eval_results = {'split': split, 'checkpoint': checkpoint,
                    'threshold': threshold, 'n_samples': len(ds)}

    if 'presence_logits' in all_out[0]:
        m = _eval_presence_metrics(all_out, all_batch, threshold=threshold)
        print_presence_table(m, split, horizon, checkpoint, best_epoch)
        eval_results['presence'] = {
            'exact_match_acc':   round(m['exact_acc'],   6),
            'hamming_loss':      round(m['hamming'],     6),
            'jaccard':           round(m['jaccard'],     6),
            'pred_cardinality':  round(m['pred_card'],   6),
            'true_cardinality':  round(m['true_card'],   6),
            'macro_f1':          round(m['macro_f1'],    6),
            'macro_precision':   round(m['macro_prec'],  6),
            'macro_recall':      round(m['macro_rec'],   6),
            'macro_specificity': round(m['macro_spec'],  6),
            'weighted_f1':       round(m['weighted_f1'], 6),
            'micro_f1':          round(m['micro_f1'],    6),
            'micro_precision':   round(m['micro_prec'],  6),
            'micro_recall':      round(m['micro_rec'],   6),
            'per_class': {
                EVAL_CLASS_NAMES[i]: {
                    'f1':          round(float(m['f1'][i]),   6),
                    'precision':   round(float(m['prec'][i]), 6),
                    'recall':      round(float(m['rec'][i]),  6),
                    'specificity': round(float(m['spec'][i]), 6),
                    'support':     int(m['sup'][i]),
                }
                for i in range(N_LABEL_DIMS)
            },
        }

    if 'proportion_logits' in all_out[0] or 'proportion' in all_out[0]:
        pres_thr = config.get('presence_threshold',
                              raw_cfg.get('loss', {}).get('presence_threshold', 0.1))
        pm = _eval_proportion_metrics(all_out, all_batch,
                                      presence_threshold=pres_thr)
        print_proportion_table(pm, split, horizon, checkpoint, best_epoch)
        eval_results['proportion'] = pm

    out_dir = output_dir or os.path.dirname(checkpoint)
    os.makedirs(out_dir, exist_ok=True)

    if results_path and os.path.exists(results_path):
        with open(results_path) as fh:
            saved = json.load(fh)
        saved[split] = eval_results
        with open(results_path, 'w') as fh:
            json.dump(saved, fh, indent=2)
        print(f"  Evaluation metrics saved → {results_path}\n")
    else:
        out_path = os.path.join(out_dir, f'eval_{split}.json')
        with open(out_path, 'w') as fh:
            json.dump(eval_results, fh, indent=2)
        print(f"  Results saved → {out_path}\n")


def evaluate_only(config: dict, checkpoint: str):
    split     = config.get('eval_split',     'test')
    threshold = config.get('eval_threshold', 0.5)

    print(f"\n{'='*64}")
    print(f"  MIL Sea Ice Forecast V2 — Evaluate only")
    print(f"{'='*64}")
    print(f"  Checkpoint : {checkpoint}")
    print(f"  Split      : {split}")
    print(f"  Threshold  : {threshold}\n")

    best_epoch   = None
    results_path = os.path.join(os.path.dirname(checkpoint), 'results.json')
    if os.path.exists(results_path):
        with open(results_path) as fh:
            saved = json.load(fh)
        best_epoch = saved.get('best_epoch')

    run_evaluation(
        config       = config,
        checkpoint   = checkpoint,
        split        = split,
        threshold    = threshold,
        best_epoch   = best_epoch,
        results_path = None,
        output_dir   = os.path.dirname(checkpoint),
    )


# ═════════════════════════════════════════════════════════════════════════════
# Split building
# ═════════════════════════════════════════════════════════════════════════════

def build_splits_from_config(config: dict, raw_cfg: dict | None = None) -> dict:
    """Build (and write to disk) the train/val/test split JSONs from a
    flat config. This is the single source of truth for split creation —
    the baseline (baseline_train.py) only READS the JSONs written here.

    history_len and horizon_steps are counted in ICE CHARTS, not days.
    """
    raw_cfg  = raw_cfg if raw_cfg is not None else config.get('_raw_cfg', {})
    agencies = raw_cfg.get('filter', {}).get('agencies', None)
    return make_split_by_method(
        method        = config.get('split_method', 'region'),
        patch_dir     = config['patch_dir'],
        horizon_steps = config.get('horizon_steps',
                                   config.get('horizon_days', 1)),
        train_frac    = config.get('train_frac',   0.70),
        val_frac      = config.get('val_frac',     0.15),
        test_frac     = config.get('test_frac',    0.15),
        seed          = config.get('split_seed',   42),
        history_len   = config.get('history_len',  None),
        agencies      = agencies,
        max_gap_days  = config.get('max_gap_days', None),
        suffix        = config.get('split_dir_suffix', ''),
    )


def make_splits_only(config: dict):
    """run.mode = make_splits — build the train/val/test JSONs and exit.
    Run this once with the flat config; afterwards both this trainer and the
    baseline read the exact same splits."""
    print(f"\n{'='*64}")
    print(f"  MIL Sea Ice Forecast V2 — Build splits only")
    print(f"{'='*64}")
    print(f"  Patch dir      : {config['patch_dir']}")
    print(f"  Split method   : {config.get('split_method', 'region')}")
    print(f"  History len    : {config.get('history_len') or 'all'} chart(s)")
    print(f"  Horizon        : "
          f"{config.get('horizon_steps', config.get('horizon_days', 1))} chart(s) ahead")
    splits = build_splits_from_config(config)
    print(f"\n  Done — train={len(splits['train'])}  "
          f"val={len(splits['val'])}  test={len(splits['test'])}")
    print(f"  The baseline (baseline_train.py) will now read these JSONs.")


# ═════════════════════════════════════════════════════════════════════════════
# Optimizer param groups (two-LR scheme for trainable backbone)
# ═════════════════════════════════════════════════════════════════════════════

def make_param_groups(model: nn.Module, base_lr: float, backbone_lr: float,
                      weight_decay: float):
    bb_params, head_params = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if 'backbone.net.' in n:
            bb_params.append(p)
        else:
            head_params.append(p)
    groups = []
    if bb_params:
        groups.append({'params': bb_params,   'lr': backbone_lr,
                       'weight_decay': weight_decay})
    if head_params:
        groups.append({'params': head_params, 'lr': base_lr,
                       'weight_decay': weight_decay})
    return groups


# ═════════════════════════════════════════════════════════════════════════════
# Train
# ═════════════════════════════════════════════════════════════════════════════

def train_v2(config: dict, config_path: str):
    model_cfg     = config.get('model_cfg', {})
    mods_cfg      = config.get('modalities_cfg', {})
    raw_cfg       = config.get('_raw_cfg', {})
    mil_mode      = model_cfg.get('mil_mode', 'flat').lower()
    label_mode    = model_cfg.get('label_mode', 'both').lower()
    backbone_mode = model_cfg.get('backbone_mode', 'precomputed').lower()
    patch_dir     = config['patch_dir']

    backbone = model_cfg.get('patch_encoder', {}).get('backbone', 'resnet50')
    # feat_dim: explicit model.feat_dim wins (swapped backbones, see eval path).
    feat_dim = model_cfg.get('feat_dim') or FEAT_DIMS.get(backbone, 2048)
    feat_tag = model_cfg.get('feat_tag', '')
    mod_tag  = modality_tag(mods_cfg)        # enabled channels → filename suffix

    _dev_str = config.get('device', 'cuda:0' if torch.cuda.is_available() else 'cpu')
    device   = torch.device(_dev_str)
    os.makedirs(config['output_dir'], exist_ok=True)

    seed = config.get('train_seed', config.get('split_seed', 42))
    set_seed(seed)

    print(f"\n{'='*64}")
    print(f"  MIL Sea Ice Forecast — Training V2 (standalone)")
    print(f"{'='*64}")
    print(f"  Device         : {device}  ({torch.cuda.device_count()} GPU(s))")
    print(f"  Seed           : {seed}")
    print(f"  MIL mode       : {mil_mode}")
    print(f"  Label mode     : {label_mode}")
    print(f"  Backbone mode  : {backbone_mode}")
    print(f"  Backbone       : {backbone}")

    # Show active channels right at startup (helpful for sanity-checking
    # that the modalities config matches what's actually being loaded).
    _active_channels = get_active_channels(mods_cfg)
    if _active_channels:
        _enabled_mods = [name for name, m in mods_cfg.items() if m.get('enabled')]
        print(f"  Modalities ON  : {_enabled_mods}")
        print(f"  Channels ({len(_active_channels):>2d})   : {_active_channels}")
    else:
        print(f"  Channels       : (none — all modalities disabled in config)")

    print(f"  V2 flags       : normalize_features="
          f"{model_cfg.get('normalize_features', False)}  "
          f"use_instance_classifier="
          f"{model_cfg.get('use_instance_classifier', True)}")
    print(f"  Horizon        : "
          f"{config.get('horizon_steps', config.get('horizon_days', 1))} chart(s) ahead")
    print(f"  History len    : {config.get('history_len') or 'all'} chart(s)")
    print(f"  Split method   : {config.get('split_method', 'region')}")
    print(f"  Split policy   : {config.get('split_policy', 'auto')}")

    # ── Splits ───────────────────────────────────────────────────────────────
    # split_policy:
    #   auto  → load existing JSONs, build them if missing (default)
    #   build → always (re)build train/val/test JSONs
    #   load  → require existing JSONs; fail if missing
    agencies     = raw_cfg.get('filter', {}).get('agencies', None)
    split_policy = str(config.get('split_policy', 'auto')).lower()
    print(f"\n  Building/loading split ...")
    if agencies:
        print(f"  Agency filter  : {agencies}")
    splits = None
    if split_policy != 'build':
        try:
            train_doc = load_split(patch_dir, 'train', agencies=agencies,
                                   method=config.get('split_method', 'region'),
                                   suffix=config.get('split_dir_suffix', ''))
            val_doc   = load_split(patch_dir, 'val',   agencies=agencies,
                                   method=config.get('split_method', 'region'),
                                   suffix=config.get('split_dir_suffix', ''))
            splits = {'train': train_doc['samples'], 'val': val_doc['samples']}
            print(f"  Loaded existing splits "
                  f"(train={len(splits['train'])}  val={len(splits['val'])})")
        except FileNotFoundError:
            if split_policy == 'load':
                raise
    if splits is None:
        splits = build_splits_from_config(config, raw_cfg)

    # ── Datasets / loaders ───────────────────────────────────────────────────
    if backbone_mode in ('trainable', 'cached_stem'):
        active_channels = get_active_channels(mods_cfg)
        if not active_channels:
            raise ValueError("No active channels — check `modalities` in config.")
        norm_mode = raw_cfg.get('normalization', {}).get('mode', 'agency')
        # cached_stem → load feat3.npy (frozen-stem layer3 maps) instead of
        # raw patches. Run precompute_layer3.py once before training.
        feature_mode = 'feat3' if backbone_mode == 'cached_stem' else 'raw'
        # Per-worker LRU of processed scene tensors (0 disables).
        scene_cache  = int(config.get('scene_cache_size', 8))
        # Optional: cap patches per polygon to avoid feeding tens of thousands
        # of patches per batch through the trainable backbone.  Read from
        # `training.max_patches_per_poly` in the YAML; null/0 = no cap.
        max_pp   = config.get('max_patches_per_poly', None)
        if max_pp in (0, '0'):
            max_pp = None
        pres_thr = raw_cfg.get('loss', {}).get('presence_threshold', 0.1)
        train_ds  = RawSeaIceForecastDataset(
            splits['train'], patch_dir, active_channels,
            agencies=agencies, norm_mode=norm_mode,
            max_patches_per_poly=max_pp,
            patch_sample_seed=config.get('split_seed', 42),
            presence_threshold=pres_thr,
            feature_mode=feature_mode,
            scene_cache_size=scene_cache)
        val_ds    = RawSeaIceForecastDataset(
            splits['val'],   patch_dir, active_channels,
            agencies=agencies, norm_mode=norm_mode,
            max_patches_per_poly=max_pp,
            patch_sample_seed=config.get('split_seed', 42),
            presence_threshold=pres_thr,
            feature_mode=feature_mode,
            scene_cache_size=scene_cache)
        if max_pp:
            print(f"  Patch cap      : {max_pp} per polygon")
    else:
        pres_thr = raw_cfg.get('loss', {}).get('presence_threshold', 0.1)
        drop_bergy = bool(raw_cfg.get('data', {}).get('drop_bergy', False))
        train_ds   = SeaIceForecastDataset(splits['train'], patch_dir,
                                           feat_dim, agencies=agencies,
                                           presence_threshold=pres_thr,
                                           feat_tag=feat_tag, modality=mod_tag,
                                           drop_bergy=drop_bergy)
        val_ds     = SeaIceForecastDataset(splits['val'],   patch_dir,
                                           feat_dim, agencies=agencies,
                                           presence_threshold=pres_thr,
                                           feat_tag=feat_tag, modality=mod_tag,
                                           drop_bergy=drop_bergy)

    collate_fn  = get_collate_fn(mil_mode, backbone_mode)

    if len(train_ds) == 0:
        print("\n  ERROR: no training samples."); return

    batch_size  = config.get('batch_size', 16)
    num_workers = config.get('num_workers', 4)
    loader_gen  = make_loader_generator(seed)
    # persistent_workers keeps DataLoader workers (and therefore the
    # per-worker scene LRU cache) alive across epochs.
    persist = num_workers > 0
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              collate_fn=collate_fn, num_workers=num_workers,
                              pin_memory=device.type == 'cuda',
                              persistent_workers=persist,
                              worker_init_fn=seed_worker, generator=loader_gen)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False,
                              collate_fn=collate_fn, num_workers=num_workers,
                              pin_memory=device.type == 'cuda',
                              persistent_workers=persist,
                              worker_init_fn=seed_worker,
                              generator=make_loader_generator(seed))

    print(f"\n  Samples — train: {len(train_ds)}  val: {len(val_ds)}")
    print(f"  Batches — train: {len(train_loader)}  val: {len(val_loader)}\n")

    # ── Build V2 model (auto in_chans for trainable) ─────────────────────────
    active_channels = get_active_channels(mods_cfg)
    if backbone_mode == 'trainable':
        pe_cfg = model_cfg.setdefault('patch_encoder', {})
        if pe_cfg.get('in_chans') in (None, 'auto'):
            if not active_channels:
                raise ValueError("No active channels — check `modalities`.")
            pe_cfg['in_chans'] = len(active_channels)
            print(f"  [auto] patch_encoder.in_chans = {pe_cfg['in_chans']}")
    elif backbone_mode == 'cached_stem':
        print(f"  [note] backbone_mode=cached_stem → in_chans/freeze_until are "
              f"ignored; backbone/pretrained must match precompute_layer3.py "
              f"(see feat3.json).")
    else:
        print(f"  [note] backbone_mode=precomputed → channel set is fixed by "
              f"precompute.py (not by this config's `modalities`).")

    model = build_model_v2(model_cfg).to(device)
    n_p   = sum(p.numel() for p in model.parameters())
    n_t   = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Model          : {model.__class__.__name__}")
    print(f"  Parameters     : {n_p:,}  (trainable: {n_t:,})")

    # ── Loss ─────────────────────────────────────────────────────────────────
    loss_cfg = config.get('loss', config.get('_raw_cfg', {}).get('loss', {}))
    pos_w = None
    if loss_cfg.get('use_pos_weight', True) and label_mode in ('presence', 'both'):
        pos_w = compute_pos_weight(train_loader, n_classes=N_LABEL_DIMS)
        print(f"  pos_weight     : {[f'{x:.2f}' for x in pos_w.tolist()]}")
        pos_w = pos_w.to(device)

    # Per-class weighting of the KL (composition) loss — imbalance ablation.
    # 'none' ⇒ unweighted (reproduces the main table exactly).
    class_w    = None
    cw_scheme  = str(loss_cfg.get('class_weights', 'none')).lower()
    if cw_scheme not in ('none', '') and label_mode in ('proportion', 'both'):
        class_w = compute_class_weights(train_loader, cw_scheme, n_classes=N_LABEL_DIMS)
        print(f"  class_weights  [{cw_scheme}]: {[f'{x:.2f}' for x in class_w.tolist()]}")
        class_w = class_w.to(device)

    criterion = IceForecastLossV2(
        label_mode          = label_mode,
        proportion_weight   = loss_cfg.get('proportion_weight', 1.0),
        presence_weight     = loss_cfg.get('presence_weight',   1.0),
        mil_aux_weight      = loss_cfg.get('mil_aux_weight',    0.3),
        presence_pos_weight = pos_w,
        use_focal           = loss_cfg.get('use_focal',         False),
        focal_gamma         = loss_cfg.get('focal_gamma',       2.0),
        focal_alpha         = loss_cfg.get('focal_alpha',       0.25),
        class_weights       = class_w,
    ).to(device)

    # ── Optimizer ────────────────────────────────────────────────────────────
    base_lr      = config.get('lr',           1e-3)
    weight_decay = config.get('weight_decay', 1e-4)
    if backbone_mode in ('trainable', 'cached_stem'):
        # cached_stem: layer4 lives under backbone.net.* too, so it gets the
        # lower backbone LR — same as trainable + freeze_until=4.
        backbone_lr = config.get('backbone_lr', base_lr * 0.1)
        groups = make_param_groups(model, base_lr, backbone_lr, weight_decay)
        optimizer = AdamW(groups)
        print(f"  LR             : heads={base_lr}  backbone={backbone_lr}")
    else:
        optimizer = AdamW(model.parameters(), lr=base_lr,
                          weight_decay=weight_decay)
        print(f"  LR             : {base_lr}")

    epochs    = config.get('epochs', 100)
    # Paper (App. B, Table 5): CoMILCast-CG learning rate 1e-3, cosine to 1e-6.
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)

    # ── AMP / grad accum ─────────────────────────────────────────────────────
    use_amp          = bool(config.get('mixed_precision', False)) and device.type == 'cuda'
    grad_accum_steps = max(1, int(config.get('grad_accum_steps', 1)))
    scaler           = torch.amp.GradScaler('cuda') if use_amp else None
    if use_amp:
        print(f"  Mixed precision: ON (fp16 autocast)")
    if grad_accum_steps > 1:
        print(f"  Gradient accum : {grad_accum_steps} steps "
              f"(effective batch = {batch_size * grad_accum_steps})")

    # ── Run dir ──────────────────────────────────────────────────────────────
    run_name = f"{mil_mode}_{label_mode}_v2_{backbone_mode}"
    paths    = setup_output_dir(config['output_dir'], run_name)
    shutil.copy(config_path, paths['cfg_copy'])
    print(f"  Run dir        : {paths['run_dir']}\n")

    monitor      = config.get('monitor', 'f1_presence_macro')
    monitor_mode = config.get('monitor_mode', 'auto')
    if monitor_mode == 'auto':
        _MIN = {'val_loss', 'loss', 'hamming', 'kl_proportion',
                'mae_proportion', 'rmse_proportion', 'jsd', 'aitchison',
                'tvd', 'hellinger', 'crps', 'nll'}
        monitor_mode = 'min' if monitor in _MIN else 'max'
    higher_is_better = (monitor_mode == 'max')
    best_val = -float('inf') if higher_is_better else float('inf')
    best_m   = {}
    # Paper: early stopping on validation MAE (`monitor: mae_proportion`),
    # patience 20; the best-validation checkpoint is the one tested.
    patience = config.get('patience', 20); no_imp = 0
    print(f"  Monitor        : {monitor}  (mode={monitor_mode})\n")

    # ── Training loop ────────────────────────────────────────────────────────
    for epoch in range(1, epochs + 1):
        t0  = time.time()
        trm = train_one_epoch(model, train_loader, optimizer, criterion,
                              device, f"  Ep {epoch:3d}/{epochs} [train]",
                              scaler=scaler, grad_accum_steps=grad_accum_steps)
        vlm = eval_epoch(model, val_loader, criterion,
                         device, f"  Ep {epoch:3d}/{epochs} [val]  ",
                         use_amp=use_amp)
        ela = time.time() - t0
        lr_ = scheduler.get_last_lr()[0]
        scheduler.step()

        log_epoch(paths['train_log'], epoch, trm, vlm, lr_, ela)

        parts = [f"  Epoch {epoch:3d}/{epochs}  [{ela:.1f}s]  lr={lr_:.2e}",
                 f"  train loss={trm['loss']:.4f}"]
        if 'f1_presence_macro' in trm:
            parts.append(f"f1={trm['f1_presence_macro']:.3f}")
        elif 'mae_proportion' in trm:
            parts.append(f"mae={trm['mae_proportion']:.4f}")
        parts.append(f"  ||  val loss={vlm['loss']:.4f}")
        for k in ('f1_presence_macro', 'jaccard', 'hamming',
                  'mae_proportion', 'rmse_proportion', 'kl_proportion'):
            if k in vlm:
                parts.append(f"{k.split('_')[0]}={vlm[k]:.3f}")
        print("  ".join(parts))

        torch.save(model.state_dict(), paths['last_model'])

        tracked = (vlm['loss'] if monitor in ('val_loss', 'loss')
                   else vlm.get(monitor, vlm['loss']))
        improved = ((tracked > best_val) if higher_is_better
                    else (tracked < best_val))

        if improved:
            best_val = tracked; best_m = {'epoch': epoch, **vlm}
            torch.save(model.state_dict(), paths['best_model'])
            no_imp = 0
            print(f"    ✓ Best model saved ({monitor}={best_val:.4f})")
        else:
            no_imp += 1
            if no_imp >= patience:
                print(f"\n  Early stopping at epoch {epoch}")
                break

    save_results(paths['results'], best_m, config, raw_cfg)
    print(f"\n  Best → epoch={best_m.get('epoch',-1)}  "
          f"{monitor}={best_val:.4f}  loss={best_m.get('loss',0):.4f}")

    # ── Post-training test evaluation ────────────────────────────────────────
    print(f"\n  Running post-training evaluation on test split ...")
    run_evaluation(
        config       = config,
        checkpoint   = paths['best_model'],
        split        = 'test',
        threshold    = config.get('eval_threshold', 0.5),
        best_epoch   = best_m.get('epoch', -1),
        results_path = paths['results'],
        output_dir   = paths['run_dir'],
    )


# ═════════════════════════════════════════════════════════════════════════════
# CLI
# ═════════════════════════════════════════════════════════════════════════════

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='V2 MIL Sea Ice Forecast (standalone)')
    parser.add_argument('--config',     default='config_flat_v2.yaml')
    parser.add_argument('--mode',       default=None,
                        choices=['train', 'evaluate', 'train+evaluate',
                                 'make_splits'],
                        help='Override run.mode')
    parser.add_argument('--checkpoint', default=None,
                        help='Path to .pt file (for mode=evaluate)')
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.mode:
        cfg['run_mode'] = args.mode.lower()
    if args.checkpoint:
        cfg['checkpoint'] = args.checkpoint

    run_mode   = cfg.get('run_mode', 'train+evaluate').lower()
    checkpoint = cfg.get('checkpoint') or None

    print(f"Config : {args.config}")
    print(f"Mode   : {run_mode}")

    if run_mode in ('train', 'train+evaluate'):
        train_v2(cfg, args.config)
    elif run_mode == 'make_splits':
        make_splits_only(cfg)
    elif run_mode == 'evaluate':
        if not checkpoint:
            parser.error("mode=evaluate requires --checkpoint or run.checkpoint")
        evaluate_only(cfg, checkpoint)
    else:
        parser.error(f"Unknown run.mode '{run_mode}'.")

