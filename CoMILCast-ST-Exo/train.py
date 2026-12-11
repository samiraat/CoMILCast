"""
train.py — training / evaluation entry point for CoMILCast-ST-Exo
=================================================================

Trains the factorized space-time forecaster (model.py) conditioned on the AMSR2/ERA5
exogenous covariates (Methodology › "Conditioning on Exogenous Covariates";
run precompute_context.py first) on the instance
tensor built by data.py.

Paper references:
  * Methodology › "Training Objective and Evaluation" — the training loss is
    L_prop = D_KL(pi_{t+h} || pi_hat_{t+h})  (`proportion_loss`).  MAE and JSD
    are computed by metrics.deterministic_metrics.
  * Experimental Evaluation › "Experimental Setup" and Supplementary App. B,
    Table 5 — AdamW, constant learning rate 5e-4, weight decay 1e-4, batch 2 with
    4-step gradient accumulation (effective batch 8), at most 100 epochs, early
    stopping with patience 20 on validation MAE, fp16 mixed precision.  The
    best-validation checkpoint is the one evaluated on test.

Losses
------
  proportion :  KL( target_composition || predicted_composition )   (weak label)
  recon      :  1 - cosine( predicted_next_embedding, true_next_embedding )
                over observed target instances.  Weight `training.aux_weight`
                = 0.0 in every paper config (the alpha = 0 setting), so it does
                not affect training; it is kept for the reconstruction ablation.

Run
---
  conda activate comilcast
  python train.py --config configs/<name>.yaml
  python train.py --config <cfg> --smoke 3     # 3-step sanity check
"""

from __future__ import annotations
import os
import sys
import json
import time
import argparse
import yaml
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from data import InstanceScatterDataset, collate_instances, load_samples, CLASS_NAMES
from model import build_model

# Reuse the canonical deterministic compositional metrics so this model reports
# the SAME regression + classification set as every other model in the paper
# convlstm / factorized siblings (mae, rmse, r2, kl_div, jsd, tvd, hellinger,
# aitchison, top1_acc, per_class_mae) — the shared compositional metric suite.
# exactly like factorized_spacetime_TS / latent_bridge_TS do.
from metrics import deterministic_metrics  # noqa: E402


# ─────────────────────────────────────────────────────────────────────────────
# Loss
# ─────────────────────────────────────────────────────────────────────────────

def proportion_loss(pred, target):
    """KL(target || pred) for two simplex vectors (B, C).

    Paper: Methodology › "Training Objective and Evaluation" — the only
    training loss of the paper models, L_prop = D_KL(pi_{t+h} || pi_hat_{t+h}).
    (The recon term below has weight aux_weight = 0 in every paper config.)"""
    pred = pred.clamp_min(1e-8)
    target = target.clamp_min(1e-8)
    return (target * (target.log() - pred.log())).sum(dim=1).mean()


def recon_loss(pred, target, tile_mask):
    """1 - cosine similarity over observed target tiles. pred/target (B,H,W,F)."""
    if tile_mask.sum() == 0:
        return pred.new_zeros(())
    cos = F.cosine_similarity(pred, target, dim=-1)      # (B,H,W)
    m = tile_mask.float()
    return (1.0 - cos * m).sum() / m.sum().clamp_min(1.0)


# ─────────────────────────────────────────────────────────────────────────────
# Eval
# ─────────────────────────────────────────────────────────────────────────────

def _presence_metrics(pred, tgt, threshold):
    """FULL implied-presence classification suite (same definitions as
    CoMILCast-CG so the two models are directly comparable): per-class + macro/micro/
    weighted F1, precision, recall, specificity, plus Jaccard, Hamming and
    exact-match.  `pred`/`tgt` are (N, C) proportion tensors; presence is
    `proportion > threshold` per class.  The global micro F1 is exposed as the
    flat `f1`/`precision`/`recall` keys (back-compat with the training loop)."""
    p = (pred > threshold).float()
    t = (tgt > threshold).float()

    tp = (p * t).sum(0)
    fp = (p * (1 - t)).sum(0)
    fn = ((1 - p) * t).sum(0)
    tn = ((1 - p) * (1 - t)).sum(0)
    eps = 1e-8

    prec = tp / (tp + fp + eps)
    rec  = tp / (tp + fn + eps)
    f1   = 2 * prec * rec / (prec + rec + eps)
    spec = tn / (tn + fp + eps)
    sup  = t.sum(0)
    mask = sup > 0

    macro_f1   = f1[mask].mean().item()   if mask.any() else 0.0
    macro_prec = prec[mask].mean().item() if mask.any() else 0.0
    macro_rec  = rec[mask].mean().item()  if mask.any() else 0.0
    macro_spec = spec[mask].mean().item() if mask.any() else 0.0
    w = sup / (sup.sum() + eps)
    weighted_f1 = (f1 * w).sum().item()

    tp_s, fp_s, fn_s = tp.sum(), fp.sum(), fn.sum()
    micro_prec = (tp_s / (tp_s + fp_s + eps)).item()
    micro_rec  = (tp_s / (tp_s + fn_s + eps)).item()
    micro_f1   = (2 * micro_prec * micro_rec / (micro_prec + micro_rec + eps))

    exact = (p == t).all(dim=-1).float().mean().item()
    hamming = (p != t).float().mean().item()
    inter = (p * t).sum(1)
    union = (p + t).clamp(max=1).sum(1)
    jaccard = (inter / (union + eps)).mean().item()

    per_class = {CLASS_NAMES[i]: {
        "f1":          round(float(f1[i]),   6),
        "precision":   round(float(prec[i]), 6),
        "recall":      round(float(rec[i]),  6),
        "specificity": round(float(spec[i]), 6),
        "support":     int(sup[i].item()),
    } for i in range(len(CLASS_NAMES))}

    return {
        "precision": round(micro_prec, 6), "recall": round(micro_rec, 6),
        "f1": round(micro_f1, 6),
        "macro_f1": round(macro_f1, 6), "macro_precision": round(macro_prec, 6),
        "macro_recall": round(macro_rec, 6), "macro_specificity": round(macro_spec, 6),
        "weighted_f1": round(weighted_f1, 6),
        "micro_f1": round(micro_f1, 6), "micro_precision": round(micro_prec, 6),
        "micro_recall": round(micro_rec, 6),
        "exact_match_acc": round(exact, 6), "hamming_loss": round(hamming, 6),
        "jaccard": round(jaccard, 6),
        "per_class": per_class,
    }


@torch.no_grad()
def evaluate(model, loader, device, presence_threshold=0.1):
    model.eval()
    preds, tgts = [], []
    for batch in loader:
        feats = batch["feats"].to(device)
        mask = batch["mask"].to(device)
        deltas = batch["deltas"].to(device)
        target = batch["target_prop"].to(device)
        label_hist = batch["label_hist"].to(device)
        context_hist = batch["context_hist"].to(device)
        context_target = batch["context_target"].to(device)
        out = model(feats, mask, deltas, label_hist=label_hist,
                    context_hist=context_hist, context_target=context_target)
        preds.append(out["proportion"].float().cpu())
        tgts.append(target.float().cpu())
    if not preds:
        return {"mae": 0.0, "f1": 0.0, "precision": 0.0, "recall": 0.0}
    pred = torch.cat(preds, dim=0)
    tgt = torch.cat(tgts, dim=0)

    metrics = deterministic_metrics(pred, tgt)            # regression + class.
    metrics.update(_presence_metrics(pred, tgt, presence_threshold))
    return metrics


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--smoke", type=int, default=0,
                    help="run only N training steps then a quick eval (sanity).")
    ap.add_argument("--device", default=None,
                    help="override paths.device (e.g. cuda:0) so a queue can "
                         "target whichever GPU is free without rewriting "
                         "configs. Default: whatever the config says.")
    args = ap.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    paths = cfg["paths"]
    patch_dir = paths["patch_dir"]
    out_dir = paths["output_dir"]
    os.makedirs(out_dir, exist_ok=True)
    device = torch.device((args.device or paths.get("device", "cuda:0"))
                          if torch.cuda.is_available() else "cpu")

    agencies    = cfg.get("filter", {}).get("agencies")
    feat_suffix = paths.get("feat_suffix", "")
    dcfg = cfg.get("data", {})
    method = dcfg.get("method", "region")
    split_suffix = dcfg.get("split_dir_suffix", "")   # history/horizon sweep tag
    pres_th = dcfg.get("presence_threshold", 0.1)
    with_aux = dcfg.get("with_aux_target", True)

    tcfg = cfg["training"]
    # PAPER: deterministic per-seed runs for the main-table seed variance.
    seed = int(tcfg.get("train_seed", tcfg.get("seed", 42)))
    import random as _random
    _random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    print(f"Seed: {seed}")
    bs = tcfg.get("batch_size", 2)
    nw = tcfg.get("num_workers", 8)
    epochs = tcfg.get("epochs", 100)
    accum = tcfg.get("grad_accum_steps", 1)
    use_amp = tcfg.get("mixed_precision", True) and device.type == "cuda"
    aux_w = tcfg.get("aux_weight", 1.0) if with_aux else 0.0
    prop_w = tcfg.get("prop_weight", 1.0)
    patience = tcfg.get("patience", 20)

    readout = cfg.get("model", {}).get("readout", "per_tile")
    print(f"Readout: {readout} | recon SSL: "
          f"{cfg.get('model', {}).get('predict_recon', True) and with_aux}")

    # ── data ──  (loads the SAME splits the fast MIL runs use)
    print("Loading splits …" + (f"  (suffix={split_suffix})" if split_suffix else ""))
    tr_s = load_samples(patch_dir, "train", agencies, method, suffix=split_suffix)
    va_s = load_samples(patch_dir, "val", agencies, method, suffix=split_suffix)
    te_s = load_samples(patch_dir, "test", agencies, method, suffix=split_suffix)
    if args.smoke:
        tr_s, va_s, te_s = tr_s[: args.smoke * bs], va_s[:4], te_s[:4]

    ctx_cfg = cfg.get("context", {}) or {}
    ds_kw = dict(patch_dir=patch_dir, agencies=agencies,
                 presence_threshold=pres_th, with_aux_target=with_aux,
                 feat_suffix=feat_suffix,
                 context_enabled=bool(ctx_cfg.get("enabled", False)),
                 context_tag=ctx_cfg.get("tag", ""),
                 n_context=len(ctx_cfg.get("channels", [])) or 9)
    tr_ds = InstanceScatterDataset(tr_s, **ds_kw)
    va_ds = InstanceScatterDataset(va_s, **ds_kw)
    te_ds = InstanceScatterDataset(te_s, **ds_kw)
    feat_dim = tr_ds.feat_dim

    dl_kw = dict(batch_size=bs, collate_fn=collate_instances,
                 num_workers=0 if args.smoke else nw,
                 pin_memory=(device.type == "cuda"))
    tr_dl = DataLoader(tr_ds, shuffle=True, **dl_kw)
    va_dl = DataLoader(va_ds, shuffle=False, **dl_kw)
    te_dl = DataLoader(te_ds, shuffle=False, **dl_kw)

    # ── model ──
    model = build_model(cfg, feat_dim).to(device)
    n_par = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model: {model.__class__.__name__}({readout}) | {n_par/1e6:.2f}M params | "
          f"feat_dim={feat_dim} | device={device}")

    # Paper (Experimental Setup; App. B, Table 5): AdamW, constant learning
    # rate 5e-4, weight decay 1e-4, batch 2 x gradient accumulation 4
    # (effective batch 8), early stopping on validation MAE with patience 20.
    opt = torch.optim.AdamW(model.parameters(),
                            lr=tcfg.get("lr", 1e-3),
                            weight_decay=tcfg.get("weight_decay", 1e-4))
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_mae = float("inf")
    best_epoch = -1
    bad = 0
    ckpt = os.path.join(out_dir, "best.pt")

    for epoch in range(1, epochs + 1):
        model.train()
        opt.zero_grad(set_to_none=True)
        t0 = time.time()
        run_loss = run_kl = run_rec = 0.0
        nb = 0
        for step, batch in enumerate(tr_dl):
            feats = batch["feats"].to(device, non_blocking=True)
            mask = batch["mask"].to(device, non_blocking=True)
            deltas = batch["deltas"].to(device, non_blocking=True)
            target = batch["target_prop"].to(device, non_blocking=True)
            label_hist = batch["label_hist"].to(device, non_blocking=True)
            context_hist = batch["context_hist"].to(device, non_blocking=True)
            context_target = batch["context_target"].to(device, non_blocking=True)

            with torch.amp.autocast("cuda", enabled=use_amp):
                out = model(feats, mask, deltas, label_hist=label_hist,
                            context_hist=context_hist, context_target=context_target)
                kl = proportion_loss(out["proportion"], target)
                rec = feats.new_zeros(())
                if aux_w > 0 and "recon" in out and "tgt_feats" in batch:
                    rec = recon_loss(out["recon"],
                                     batch["tgt_feats"].to(device),
                                     batch["tgt_mask"].to(device))
                loss = prop_w * kl + aux_w * rec
            scaler.scale(loss / accum).backward()

            if (step + 1) % accum == 0:
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)

            run_loss += loss.item(); run_kl += kl.item()
            run_rec += rec.item(); nb += 1
            if args.smoke and step + 1 >= args.smoke:
                break

        va = evaluate(model, va_dl, device, pres_th)
        dt = time.time() - t0
        print(f"[{epoch:03d}] loss={run_loss/max(nb,1):.4f} "
              f"(kl={run_kl/max(nb,1):.4f} rec={run_rec/max(nb,1):.4f}) | "
              f"val_mae={va['mae']:.4f} val_f1={va['f1']:.3f} | {dt:.1f}s")

        if va["mae"] < best_mae - 1e-5:
            best_mae, best_epoch, bad = va["mae"], epoch, 0
            torch.save({"model": model.state_dict(), "cfg": cfg,
                        "feat_dim": feat_dim, "epoch": epoch}, ckpt)
            print(f"  ✓ model saved (epoch {epoch}, val_mae={va['mae']:.4f})")
        else:
            bad += 1
            if bad >= patience:
                print(f"Early stop (no val improvement for {patience} epochs).")
                break
        if args.smoke:
            break

    # ── test with best checkpoint ──
    if os.path.exists(ckpt):
        model.load_state_dict(torch.load(ckpt, map_location=device)["model"])
    te = evaluate(model, te_dl, device, pres_th)
    print(f"\nBEST epoch {best_epoch} | val_mae={best_mae:.4f}")
    print("TEST metrics")
    print(f"  Per-element     :  MAE={te['mae']:.4f}  RMSE={te['rmse']:.4f}  "
          f"R2={te['r2']:.4f}")
    print(f"  Distributional  :  KL={te['kl_div']:.4f}  JSD={te['jsd']:.4f}  "
          f"TVD={te['tvd']:.4f}  Hellinger={te['hellinger']:.4f}")
    print(f"  Compositional   :  Aitchison={te['aitchison']:.4f}")
    print(f"  Dominant top-1  :  {te['top1_acc']:.4f}")
    print(f"  Presence(>{pres_th:g}) :  F1={te['f1']:.3f}  "
          f"prec={te['precision']:.3f}  rec={te['recall']:.3f}")
    print("  Per-class MAE   :  " +
          "  ".join(f"{n}={v:.4f}"
                    for n, v in zip(CLASS_NAMES, te["per_class_mae"])))
    with open(os.path.join(out_dir, "metrics.json"), "w") as f:
        json.dump({"best_val_mae": best_mae, "best_epoch": best_epoch,
                   "readout": readout, "test": te, "classes": CLASS_NAMES},
                  f, indent=2)

    # results.json uses the same nested proportion/presence layout as
    # CoMILCast-CG, so results from all three models can be aggregated alike.
    prop_block = {k: te[k] for k in ("mae", "rmse", "r2", "kl_div", "jsd",
                                     "tvd", "hellinger", "aitchison", "top1_acc")
                  if k in te}
    prop_block["presence_macro_f1"]    = te.get("macro_f1")
    prop_block["presence_weighted_f1"] = te.get("weighted_f1")
    prop_block["presence_micro_f1"]    = te.get("micro_f1")
    prop_block["per_class_mae"] = {n: round(float(v), 6)
                                   for n, v in zip(CLASS_NAMES, te["per_class_mae"])}
    pres_block = {k: te[k] for k in ("exact_match_acc", "hamming_loss", "jaccard",
                                     "macro_f1", "macro_precision", "macro_recall",
                                     "macro_specificity", "weighted_f1", "micro_f1",
                                     "micro_precision", "micro_recall") if k in te}
    pres_block["per_class"] = te.get("per_class", {})
    with open(os.path.join(out_dir, "results.json"), "w") as f:
        json.dump({"best_val_mae": best_mae, "best_epoch": best_epoch,
                   "seed": seed, "readout": readout,
                   "test": {"proportion": prop_block, "presence": pres_block}},
                  f, indent=2)
    print(f"  ✓ results saved → {os.path.join(out_dir, 'results.json')}")


if __name__ == "__main__":
    main()
