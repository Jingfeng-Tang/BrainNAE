
import csv
import math
import os

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from utils import calculate_metrics, seed_worker, set_seed


def safe_load_state_dict(path, device="cuda"):
    try:
        return torch.load(path, map_location=device, weights_only=True)
    except TypeError:
        return torch.load(path, map_location=device)


def ensure_dir(path):
    if not os.path.isdir(path):
        os.makedirs(path, exist_ok=True)


def configure_reproducibility(seed, deterministic_strict=True):
    set_seed(seed)
    strict = bool(deterministic_strict)
    try:
        torch.use_deterministic_algorithms(True, warn_only=not strict)
    except Exception as err:
        if strict:
            raise RuntimeError(
                f"Strict deterministic mode enabled, but torch.use_deterministic_algorithms failed: {err}"
            ) from err
        torch.use_deterministic_algorithms(True, warn_only=True)


def make_torch_generator(seed):
    g = torch.Generator()
    g.manual_seed(int(seed))
    return g


def make_loader(dataset, batch_size, shuffle, num_workers, drop_last,
                worker_init_fn=None, generator=None,
                pin_memory=True, persistent_workers=True, prefetch_factor=2):
    num_workers = int(max(0, num_workers))
    kwargs = {
        "dataset": dataset,
        "batch_size": int(batch_size),
        "shuffle": bool(shuffle),
        "num_workers": num_workers,
        "drop_last": bool(drop_last),
    }
    if bool(pin_memory):
        kwargs["pin_memory"] = True
    if generator is not None:
        kwargs["generator"] = generator
    if num_workers > 0:
        kwargs["worker_init_fn"] = worker_init_fn
        kwargs["persistent_workers"] = bool(persistent_workers)
        kwargs["prefetch_factor"] = int(max(2, prefetch_factor))
    return DataLoader(**kwargs)


def cosine_lr_scheduler_with_warmup(optimizer, epoch, warmup_epoch, max_epoch, min_lr_ratio=0.1):
    warmup_epoch = max(int(warmup_epoch), 1)
    max_epoch = max(int(max_epoch), warmup_epoch + 1)
    min_lr_ratio = float(min(max(min_lr_ratio, 0.0), 1.0))

    if epoch < warmup_epoch:
        factor = float(epoch + 1) / float(warmup_epoch)
    else:
        progress = float(epoch - warmup_epoch) / float(max(max_epoch - warmup_epoch, 1))
        progress = min(max(progress, 0.0), 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        factor = min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    for pg in optimizer.param_groups:
        if "initial_lr" not in pg:
            pg["initial_lr"] = pg["lr"]
        pg["lr"] = pg["initial_lr"] * factor
    return [pg["lr"] for pg in optimizer.param_groups]


def get_class_weights_from_dataset(dataset, num_classes=2, max_weight=5.0):
    labels = np.asarray(dataset.labelList[dataset.index_list], dtype=np.int64)
    class_count = np.bincount(labels, minlength=num_classes).astype(np.float32)
    class_count = np.clip(class_count, 1.0, None)
    weights = class_count.sum() / (num_classes * class_count)
    weights = weights / weights.mean()
    weights = np.clip(weights, 1.0, float(max_weight))
    return class_count.astype(np.int64), torch.tensor(weights, dtype=torch.float32)


def maybe_enable_class_weight(class_count, class_weight, use_flag=True, imbalance_ratio=1.15):
    if not bool(use_flag):
        return None
    major = float(np.max(class_count))
    minor = float(np.min(class_count))
    ratio = major / max(minor, 1.0)
    if ratio < float(imbalance_ratio):
        return None
    return class_weight


def compute_diag_cls_loss(logits, targets, class_weight=None, label_smoothing=0.0):
    label_smoothing = float(label_smoothing)
    try:
        return F.cross_entropy(logits, targets, weight=class_weight, label_smoothing=label_smoothing)
    except TypeError:
        if label_smoothing <= 0:
            return F.cross_entropy(logits, targets, weight=class_weight)
        num_classes = logits.size(1)
        log_probs = F.log_softmax(logits, dim=1)
        with torch.no_grad():
            true_dist = torch.full_like(log_probs, label_smoothing / max(num_classes - 1, 1))
            true_dist.scatter_(1, targets.unsqueeze(1), 1.0 - label_smoothing)
        if class_weight is not None:
            sw = class_weight.gather(0, targets)
            return (-(true_dist * log_probs).sum(dim=1) * sw).mean()
        return (-(true_dist * log_probs).sum(dim=1)).mean()


def compute_state2_align_loss(img_feats, text_feats,
                              s2_margin=0.20, s2_margin_weight=0.5,
                              s2_align_target=0.82, s2_align_ceiling=0.88,
                              s2_band_weight=1.0,
                              s2_min_img_std=0.03, s2_var_weight=0.1):
    """
    Stage2 objective synced with train_stage2.py:
    1) keep sim_normal inside [target, ceiling]
    2) keep normal-abnormal margin
    """
    sim = torch.einsum("bnd,nkd->bnk", img_feats, text_feats)
    sim_normal = sim[..., 0]
    sim_abnormal = sim[..., 1]
    sim_gap = sim_normal - sim_abnormal

    low_violation = F.relu(float(s2_align_target) - sim_normal)
    high_violation = F.relu(sim_normal - float(s2_align_ceiling))
    loss_band = low_violation.mean() + high_violation.mean()
    loss_margin = F.relu(float(s2_margin) - sim_gap).mean()
    img_std = torch.std(img_feats, dim=0, unbiased=False).mean()

    # Keep signature compatibility with old callers; s2_min_img_std/s2_var_weight are intentionally unused.
    _ = s2_min_img_std
    _ = s2_var_weight

    total = float(s2_band_weight) * loss_band + float(s2_margin_weight) * loss_margin
    metrics = {
        "loss_sim_only": float((1.0 - sim_normal.mean()).item()),
        "sim_normal": float(sim_normal.mean().item()),
        "sim_normal_min": float(sim_normal.min().item()),
        "sim_normal_max": float(sim_normal.max().item()),
        "sim_normal_std": float(sim_normal.std(unbiased=False).item()),
        "sim_abnormal": float(sim_abnormal.mean().item()),
        "sim_abnormal_min": float(sim_abnormal.min().item()),
        "sim_abnormal_max": float(sim_abnormal.max().item()),
        "sim_abnormal_std": float(sim_abnormal.std(unbiased=False).item()),
        "sim_gap": float(sim_gap.mean().item()),
        "sim_gap_min": float(sim_gap.min().item()),
        "sim_gap_max": float(sim_gap.max().item()),
        "sim_gap_std": float(sim_gap.std(unbiased=False).item()),
        "sim_max_normal": float(sim_normal.max().item()),
        "img_std": float(img_std.item()),
        "loss_band": float(loss_band.item()),
        "loss_margin": float(loss_margin.item()),
        "ratio_below_target": float((sim_normal < float(s2_align_target)).float().mean().item()),
        "ratio_above_ceiling": float((sim_normal > float(s2_align_ceiling)).float().mean().item()),
    }
    return total, metrics


def build_s3_region_targets(image_logits, diagnosis_labels, topk=8, abnormal_margin=0.0, min_pos=1,
                            enforce_topk=True, dynamic_k=False,
                            dynamic_min_k=3, dynamic_max_k=8, dynamic_z=0.5,
                            bd_severity_ids=None,
                            severity_to_k=None,
                            return_bd_target_counts=False):
    
    if torch.is_tensor(image_logits):
        if image_logits.dim() != 3 or image_logits.size(-1) != 2:
            raise ValueError(f"Unexpected Stage3 image_logits shape: {tuple(image_logits.shape)}")
        
        abnormal_scores = image_logits[:, :, 1] - image_logits[:, :, 0]
    elif isinstance(image_logits, dict):
        concept_keys = list(image_logits.keys())
        abnormal_scores = torch.stack([image_logits[k][:, 1] - image_logits[k][:, 0] for k in concept_keys], dim=1)
    else:
        raise TypeError(f"Unsupported image_logits type: {type(image_logits)}")

    bsz, num_regions = abnormal_scores.size(0), abnormal_scores.size(1)
    targets = torch.zeros((bsz, num_regions), dtype=torch.long, device=diagnosis_labels.device)
    bd_mask = (diagnosis_labels == 1)
    if not bd_mask.any():
        if return_bd_target_counts:
            return targets, torch.empty((0,), device=diagnosis_labels.device, dtype=torch.float32)
        return targets

    patient_scores = abnormal_scores[bd_mask]
    bd_target_counts = []
    bd_indices = bd_mask.nonzero(as_tuple=False).squeeze(1)

    if bd_severity_ids is not None:
        
        if severity_to_k is None:
            raise ValueError("severity_to_k must be provided when bd_severity_ids is not None.")
        if bd_severity_ids.numel() != int(bd_mask.sum().item()):
            raise ValueError(
                f"bd_severity_ids size mismatch: got {bd_severity_ids.numel()}, "
                f"expected {int(bd_mask.sum().item())}"
            )
        for i in range(patient_scores.size(0)):
            s = patient_scores[i]
            sev_id = int(bd_severity_ids[i].item())
            k_i = int(severity_to_k.get(sev_id, topk))
            k_i = max(1, min(int(num_regions), k_i))
            topk_idx = torch.topk(s, k=k_i, dim=0).indices
            targets[bd_indices[i], topk_idx] = 1
            bd_target_counts.append(float(k_i))
        if return_bd_target_counts:
            return targets, torch.tensor(bd_target_counts, device=diagnosis_labels.device, dtype=torch.float32)
        return targets

    if bool(dynamic_k):
        
        min_k = max(int(dynamic_min_k), 1)
        max_k = max(int(dynamic_max_k), min_k)
        max_k = min(max_k, num_regions)
        min_k = min(min_k, max_k)
        for i in range(patient_scores.size(0)):
            s = patient_scores[i]
            tau = s.mean() + float(dynamic_z) * s.std(unbiased=False)
            k_i = int((s > tau).sum().item())
            k_i = max(min_k, min(max_k, k_i))
            topk_idx = torch.topk(s, k=k_i, dim=0).indices
            targets[bd_indices[i], topk_idx] = 1
            bd_target_counts.append(float(k_i))
    else:
        
        k = min(max(int(topk), 1), num_regions)
        min_pos = min(max(int(min_pos), 1), k)
        topk_values, topk_indices = torch.topk(patient_scores, k=k, dim=1)
        if enforce_topk:
            topk_positive_mask = torch.ones_like(topk_values, dtype=torch.long)
        else:
            topk_positive_mask = (topk_values > float(abnormal_margin)).long()
            topk_positive_mask[:, :min_pos] = 1
        patient_targets = torch.zeros_like(patient_scores, dtype=torch.long)
        patient_targets.scatter_(1, topk_indices, topk_positive_mask)
        targets[bd_mask] = patient_targets
        bd_target_counts = [float(k)] * patient_scores.size(0)

    if return_bd_target_counts:
        return targets, torch.tensor(bd_target_counts, device=diagnosis_labels.device, dtype=torch.float32)
    return targets


def compute_s3_region_loss(estimator_logits, region_targets, max_pos_weight=20.0):
    
    flat_logits = estimator_logits.reshape(-1, 2)
    flat_targets = region_targets.reshape(-1)
    num_pos = (flat_targets == 1).sum().float()
    num_neg = (flat_targets == 0).sum().float()
    if num_pos.item() > 0:
        pos_weight = torch.clamp(num_neg / (num_pos + 1e-6), min=1.0, max=float(max_pos_weight))
    else:
        pos_weight = flat_logits.new_tensor(1.0)
    class_weight = flat_logits.new_tensor([1.0, float(pos_weight)])
    loss = F.cross_entropy(flat_logits, flat_targets, weight=class_weight)
    return loss, float(pos_weight)


def compute_s3_cardinality_loss(estimator_logits, diagnosis_labels, target_bd_count=8.0, max_hc_count=0.5,
                                bd_target_counts=None, count_temp=0.10,
                                bd_severity_ids=None, severity_to_target_count=None,
                                hc_weight=1.0, bd_weight=1.0):
    """
    Stage3 abnormal-region count loss.
    HC part penalizes counts above max_hc_count; BD part matches a target count.
    """
    abn_prob = F.softmax(estimator_logits, dim=-1)[..., 1]
    _ = count_temp  # Kept for signature compatibility.
    abn_hard = (abn_prob > 0.5).to(abn_prob.dtype)
    abn_mask_ste = abn_hard + abn_prob - abn_prob.detach()
    abn_count = abn_mask_ste.sum(dim=1)

    loss = abn_count.new_tensor(0.0)
    hc_mask = (diagnosis_labels == 0)
    bd_mask = (diagnosis_labels == 1)
    hc_weight = float(hc_weight)
    bd_weight = float(bd_weight)

    if hc_mask.any() and hc_weight != 0.0:
        loss_hc = F.relu(abn_count[hc_mask] - float(max_hc_count)).mean()
        loss = loss + hc_weight * loss_hc

    if bd_mask.any() and bd_weight != 0.0:
        if bd_severity_ids is not None:
            if severity_to_target_count is None:
                raise ValueError("severity_to_target_count must be provided when bd_severity_ids is not None.")
            if bd_severity_ids.numel() != int(bd_mask.sum().item()):
                raise ValueError(
                    f"bd_severity_ids size mismatch: got {bd_severity_ids.numel()}, "
                    f"expected {int(bd_mask.sum().item())}"
                )
            target = torch.tensor(
                [float(severity_to_target_count.get(int(sid.item()), float(target_bd_count))) for sid in bd_severity_ids],
                device=abn_count.device, dtype=abn_count.dtype
            )
        elif bd_target_counts is not None and bd_target_counts.numel() == int(bd_mask.sum().item()):
            target = bd_target_counts.to(abn_count.device, dtype=abn_count.dtype)
        else:
            target = abn_count.new_full((bd_mask.sum().item(),), float(target_bd_count))
        loss_bd = F.smooth_l1_loss(abn_count[bd_mask], target)
        loss = loss + bd_weight * loss_bd
    return loss


def compute_s3_hc_soft_sparsity_loss(estimator_logits, diagnosis_labels, budget=5.0, temp=2.0):
    """
    HC-only soft sparsity penalty.
    It discourages healthy controls from having many abnormal regions without forcing BD counts.
    """
    hc_mask = (diagnosis_labels == 0)
    if not hc_mask.any():
        return estimator_logits.new_tensor(0.0)

    abn_prob = F.softmax(estimator_logits, dim=-1)[..., 1]
    hc_count = abn_prob[hc_mask].sum(dim=1)
    temp = max(float(temp), 1e-6)
    return (F.softplus((hc_count - float(budget)) / temp) * temp).mean()


def _s3_known_bd_soft_counts(estimator_logits, diagnosis_labels, bd_severity_ids=None,
                             bd_severity_known=None, count_temp=1.0):
    bd_mask = (diagnosis_labels == 1)
    if not bd_mask.any() or bd_severity_ids is None:
        return None, None

    sev = bd_severity_ids.to(device=estimator_logits.device, dtype=torch.long)
    if sev.numel() != int(bd_mask.sum().item()):
        raise ValueError(
            f"bd_severity_ids size mismatch: got {sev.numel()}, expected {int(bd_mask.sum().item())}"
        )

    if bd_severity_known is not None:
        known = bd_severity_known.to(device=estimator_logits.device, dtype=torch.bool)
        if known.numel() != sev.numel():
            raise ValueError(f"bd_severity_known size mismatch: got {known.numel()}, expected {sev.numel()}")
    else:
        known = torch.ones_like(sev, dtype=torch.bool)

    valid = known & (sev >= 0) & (sev <= 2)
    if int(valid.sum().item()) < 2:
        return None, None

    bd_logits = estimator_logits[bd_mask][valid]
    sev = sev[valid]
    logit_delta = bd_logits[..., 1] - bd_logits[..., 0]
    soft_count = torch.sigmoid(logit_delta / max(float(count_temp), 1e-6)).sum(dim=1)
    return soft_count, sev


def _compute_s3_rank_loss_from_counts(soft_count, sev, rank_temp=1.0,
                                      scale_floor=1.0, min_count=1):
    if soft_count is None or sev is None or int(soft_count.numel()) < 2:
        return None

    min_count = int(max(1, min_count))
    means = {}
    for sid in (0, 1, 2):
        sid_mask = (sev == sid)
        if int(sid_mask.sum().item()) >= min_count:
            means[sid] = soft_count[sid_mask].mean()

    terms = []
    scale = soft_count.detach().std(unbiased=False).clamp_min(max(float(scale_floor), 1e-6))
    rank_temp = max(float(rank_temp), 1e-6)
    if 0 in means and 1 in means:
        terms.append(F.softplus(((means[0] - means[1]) / scale) / rank_temp) * rank_temp)
    if 1 in means and 2 in means:
        terms.append(F.softplus(((means[1] - means[2]) / scale) / rank_temp) * rank_temp)
    if not terms:
        return None
    return torch.stack(terms).mean()


def _compute_s3_correlation_from_counts(soft_count, sev, eps=1e-6, min_count=1):
    if soft_count is None or sev is None or int(soft_count.numel()) < 2:
        return None

    min_count = int(max(1, min_count))
    valid_sids = []
    for sid in (0, 1, 2):
        if int((sev == sid).sum().item()) >= min_count:
            valid_sids.append(sid)
    if len(valid_sids) < 2:
        return None

    group_mask = torch.zeros_like(sev, dtype=torch.bool)
    for sid in valid_sids:
        group_mask = group_mask | (sev == sid)
    soft_count = soft_count[group_mask]
    sev = sev[group_mask].to(dtype=soft_count.dtype)

    count_centered = soft_count - soft_count.mean()
    sev_centered = sev - sev.mean()
    cov = (count_centered * sev_centered).mean()
    eps = max(float(eps), 1e-12)
    count_std = torch.sqrt((count_centered * count_centered).mean() + eps)
    sev_std = torch.sqrt((sev_centered * sev_centered).mean() + eps)
    corr = cov / (count_std * sev_std)
    return 1.0 - corr


def compute_s3_severity_rank_loss(estimator_logits, diagnosis_labels, bd_severity_ids=None,
                                  bd_severity_known=None, count_temp=1.0,
                                  rank_temp=1.0, scale_floor=1.0):
    """
    BD-only group rank loss: mild <= moderate <= severe.
    The violation is normalized by the current batch count std, so it does not
    impose a fixed abnormal-region gap between severity levels.
    """
    soft_count, sev = _s3_known_bd_soft_counts(
        estimator_logits=estimator_logits,
        diagnosis_labels=diagnosis_labels,
        bd_severity_ids=bd_severity_ids,
        bd_severity_known=bd_severity_known,
        count_temp=count_temp,
    )
    if soft_count is None:
        return estimator_logits.new_tensor(0.0)

    loss = _compute_s3_rank_loss_from_counts(
        soft_count=soft_count,
        sev=sev,
        rank_temp=rank_temp,
        scale_floor=scale_floor,
        min_count=1,
    )
    if loss is None:
        return estimator_logits.new_tensor(0.0)
    return loss


def compute_s3_severity_correlation_loss(estimator_logits, diagnosis_labels, bd_severity_ids=None,
                                         bd_severity_known=None, count_temp=1.0, eps=1e-6):
    """
    BD-only correlation loss: known severity id and soft abnormal count should
    be positively correlated. Unknown fallback severity samples are excluded by
    bd_severity_known.
    """
    soft_count, sev = _s3_known_bd_soft_counts(
        estimator_logits=estimator_logits,
        diagnosis_labels=diagnosis_labels,
        bd_severity_ids=bd_severity_ids,
        bd_severity_known=bd_severity_known,
        count_temp=count_temp,
    )
    if soft_count is None or torch.unique(sev).numel() < 2:
        return estimator_logits.new_tensor(0.0)

    loss = _compute_s3_correlation_from_counts(
        soft_count=soft_count,
        sev=sev,
        eps=eps,
        min_count=1,
    )
    if loss is None:
        return estimator_logits.new_tensor(0.0)
    return loss


def compute_s3_severity_monotonic_stats(severity_sums, severity_counts):
    means = {}
    for sid in (0, 1, 2):
        n = int(severity_counts.get(sid, 0))
        means[sid] = float(severity_sums.get(sid, 0.0) / n) if n > 0 else 0.0

    comparable = []
    if int(severity_counts.get(0, 0)) > 0 and int(severity_counts.get(1, 0)) > 0:
        comparable.append((means[1], means[0]))
    if int(severity_counts.get(1, 0)) > 0 and int(severity_counts.get(2, 0)) > 0:
        comparable.append((means[2], means[1]))

    if not comparable:
        monotonic = 0.0
        mono_score = 0.0
        violation = 0.0
        rate = 0.0
    else:
        violations = [max(0.0, lower_mean - higher_mean) for higher_mean, lower_mean in comparable]
        satisfied = [1.0 if higher_mean >= lower_mean else 0.0 for higher_mean, lower_mean in comparable]
        violation = float(sum(violations))
        mono_score = -violation
        rate = float(sum(satisfied) / len(satisfied))
        monotonic = 1.0 if violation <= 1e-6 else 0.0

    return {
        "sev_mild_abn": means[0],
        "sev_moderate_abn": means[1],
        "sev_severe_abn": means[2],
        "sev_mild_n": int(severity_counts.get(0, 0)),
        "sev_moderate_n": int(severity_counts.get(1, 0)),
        "sev_severe_n": int(severity_counts.get(2, 0)),
        "severity_monotonic": monotonic,
        "severity_mono_rate": rate,
        "severity_mono_violation": violation,
        "severity_mono_score": mono_score,
    }


def validate_stage14(model, dataloader, criterion_ce, state, device="cuda"):
    model.eval()
    val_loss_sum = 0.0
    num_samples = 0
    pred_list, gt_list, score_list = [], [], []
    with torch.inference_mode():
        for batch in dataloader:
            data, label = batch[:2]
            x = data.float().to(device, non_blocking=True)
            y = label.long().to(device, non_blocking=True)
            logits = model(x, state=state)
            if isinstance(logits, tuple):
                logits = logits[0]
            loss = criterion_ce(logits, y)
            bsz = int(y.size(0))
            val_loss_sum += float(loss.item()) * bsz
            num_samples += bsz
            probs = F.softmax(logits, dim=1)
            pred = torch.argmax(logits, dim=1)
            pred_list.append(pred.cpu().numpy())
            gt_list.append(y.cpu().numpy())
            score_list.append(probs[:, 1].cpu().numpy())
    if num_samples == 0:
        return 0.0, {"BMAC": 0.0, "Acc": 0.0, "AUC": 0.0, "Sens": 0.0, "Spec": 0.0, "F1": 0.0}
    pred = np.concatenate(pred_list, axis=0)
    gt = np.concatenate(gt_list, axis=0)
    score = np.concatenate(score_list, axis=0)
    metrics = calculate_metrics(gt, pred, score)
    return val_loss_sum / num_samples, metrics


SEVERITY_ID_TO_NAME = {
    0: "mild",
    1: "moderate",
    2: "severe",
}


def _new_count_bucket():
    return {"n": 0, "sum": 0.0, "mean": 0.0, "min": None, "max": None}


def _add_count(bucket, value):
    value = float(value)
    bucket["n"] += 1
    bucket["sum"] += value
    bucket["min"] = value if bucket["min"] is None else min(bucket["min"], value)
    bucket["max"] = value if bucket["max"] is None else max(bucket["max"], value)


def _finalize_count_buckets(stats):
    for bucket in stats.values():
        if not isinstance(bucket, dict):
            continue
        n = int(bucket.get("n", 0))
        bucket["mean"] = float(bucket.get("sum", 0.0)) / float(n) if n > 0 else 0.0
    return stats


def compute_abnormal_region_count_stats_from_samples(samples):
    stats = {name: _new_count_bucket() for name in SEVERITY_ID_TO_NAME.values()}
    stats["HC"] = _new_count_bucket()
    stats["overall"] = _new_count_bucket()
    samples = list(samples or [])
    for sample in samples:
        label = int(sample.get("label", -1))
        count = float(sample.get("abnormal_count", 0.0))
        if label == 0:
            _add_count(stats["HC"], count)
            continue
        if label != 1:
            continue
        sev_name = str(sample.get("severity", "unknown"))
        if sev_name not in stats:
            continue
        _add_count(stats[sev_name], count)
        _add_count(stats["overall"], count)
    _finalize_count_buckets(stats)
    stats["samples"] = samples
    return stats


def collect_abnormal_region_predictions_by_severity(
    model,
    dataloader,
    device="cuda",
    severity_id_by_real_idx=None,
    severity_known_by_real_idx=None,
    output_csv_path=None,
    concept_keys=None,
):
    """
    Run state=3 estimator inference and summarize abnormal region counts by case-group severity.

    The dataloader must return real sample indices as the third batch item when
    severity_id_by_real_idx is provided.
    """
    model.eval()
    stats = {name: _new_count_bucket() for name in SEVERITY_ID_TO_NAME.values()}
    stats["HC"] = _new_count_bucket()
    stats["overall"] = _new_count_bucket()
    samples = []
    rows = []

    if severity_id_by_real_idx is None:
        raise ValueError("severity_id_by_real_idx is required for severity-stratified abnormal region stats.")

    severity_id_by_real_idx = severity_id_by_real_idx.to(device=device, dtype=torch.long)
    if severity_known_by_real_idx is not None:
        severity_known_by_real_idx = severity_known_by_real_idx.to(device=device, dtype=torch.bool)
    concept_keys = list(concept_keys) if concept_keys is not None else None

    with torch.inference_mode():
        for batch in dataloader:
            if len(batch) < 3:
                raise ValueError(
                    "Severity-stratified abnormal region stats require dataloader batches "
                    "as (data, label, real_idx, ...). Please enable return_index=1."
                )
            data, label, real_idx = batch[:3]
            x = data.float().to(device, non_blocking=True)
            y = label.long().to(device, non_blocking=True)
            real_idx = real_idx.long().to(device, non_blocking=True)

            _, estimator_logits = model(x, state=3)
            pred = torch.argmax(estimator_logits, dim=-1)
            abnormal_count = pred.float().sum(dim=1)
            sample_severity = severity_id_by_real_idx[real_idx]
            sample_severity_known = (
                severity_known_by_real_idx[real_idx]
                if severity_known_by_real_idx is not None else torch.ones_like(sample_severity, dtype=torch.bool)
            )

            for i in range(int(y.size(0))):
                label_i = int(y[i].item())
                sev_id = int(sample_severity[i].item())
                sev_known = bool(sample_severity_known[i].item())
                count_i = float(abnormal_count[i].item())
                sev_name = SEVERITY_ID_TO_NAME.get(sev_id, "unknown") if sev_known else "unknown"
                abnormal_idx = pred[i].nonzero(as_tuple=False).flatten().detach().cpu().tolist()
                abnormal_idx_1based = [int(j) + 1 for j in abnormal_idx]
                if concept_keys is not None:
                    abnormal_names = [
                        str(concept_keys[j]) for j in abnormal_idx if 0 <= int(j) < len(concept_keys)
                    ]
                else:
                    abnormal_names = []

                if label_i == 0:
                    _add_count(stats["HC"], count_i)
                elif label_i == 1 and sev_name in stats:
                    _add_count(stats[sev_name], count_i)
                    _add_count(stats["overall"], count_i)

                samples.append({
                    "real_idx": int(real_idx[i].item()),
                    "label": label_i,
                    "severity_id": sev_id,
                    "severity_known": int(sev_known),
                    "severity": sev_name,
                    "abnormal_count": int(count_i),
                })

                if output_csv_path:
                    rows.append({
                        "real_idx": int(real_idx[i].item()),
                        "label": label_i,
                        "severity_id": sev_id,
                        "severity_known": int(sev_known),
                        "severity": sev_name,
                        "abnormal_count": int(count_i),
                        "abnormal_region_indices_1based": ";".join(str(x) for x in abnormal_idx_1based),
                        "abnormal_region_names": ";".join(abnormal_names),
                    })

    _finalize_count_buckets(stats)
    stats["samples"] = samples

    if output_csv_path:
        ensure_dir(os.path.dirname(os.path.abspath(output_csv_path)) or ".")
        fieldnames = [
            "real_idx",
            "label",
            "severity_id",
            "severity_known",
            "severity",
            "abnormal_count",
            "abnormal_region_indices_1based",
            "abnormal_region_names",
        ]
        with open(output_csv_path, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

    return stats


def merge_abnormal_region_count_stats(stats_list):
    pooled_samples = []
    for stats in stats_list:
        if stats and isinstance(stats, dict) and stats.get("samples") is not None:
            pooled_samples.extend(stats.get("samples") or [])
    if pooled_samples:
        return compute_abnormal_region_count_stats_from_samples(pooled_samples)

    merged = {name: _new_count_bucket() for name in SEVERITY_ID_TO_NAME.values()}
    merged["HC"] = _new_count_bucket()
    merged["overall"] = _new_count_bucket()
    for stats in stats_list:
        if not stats:
            continue
        for name, bucket in stats.items():
            if not isinstance(bucket, dict):
                continue
            if name not in merged:
                merged[name] = _new_count_bucket()
            n = int(bucket.get("n", 0))
            if n <= 0:
                continue
            total = float(bucket.get("sum", float(bucket.get("mean", 0.0)) * n))
            merged[name]["n"] += n
            merged[name]["sum"] += total
            bmin = bucket.get("min", None)
            bmax = bucket.get("max", None)
            if bmin is not None:
                merged[name]["min"] = float(bmin) if merged[name]["min"] is None else min(merged[name]["min"], float(bmin))
            if bmax is not None:
                merged[name]["max"] = float(bmax) if merged[name]["max"] is None else max(merged[name]["max"], float(bmax))
    return _finalize_count_buckets(merged)


def format_abnormal_region_count_stats(title, stats):
    lines = [str(title)]
    ordered = ["HC", "mild", "moderate", "severe", "overall"]
    for name in ordered:
        bucket = (stats or {}).get(name, {})
        n = int(bucket.get("n", 0))
        if n <= 0:
            lines.append(f"  {name}: n=0, mean=N/A, min=N/A, max=N/A")
            continue
        lines.append(
            f"  {name}: n={n}, sum={float(bucket.get('sum', 0.0)):.0f}, "
            f"mean={float(bucket.get('mean', 0.0)):.2f}, "
            f"min={float(bucket.get('min', 0.0)):.0f}, max={float(bucket.get('max', 0.0)):.0f}"
        )

    means = []
    for name in ["mild", "moderate", "severe"]:
        bucket = (stats or {}).get(name, {})
        means.append(float(bucket.get("mean", 0.0)) if int(bucket.get("n", 0)) > 0 else None)
    if all(v is not None for v in means):
        trend = "YES" if means[0] <= means[1] <= means[2] else "NO"
    else:
        trend = "N/A"
    lines.append(f"  trend mild<=moderate<=severe: {trend}")
    return "\n".join(lines)


def validate_stage2(model, dataloader,
                    s2_margin=0.20, s2_margin_weight=0.5,
                    s2_align_target=0.82, s2_align_ceiling=0.88,
                    s2_band_weight=1.0, s2_min_img_std=0.03, s2_var_weight=0.1,
                    device="cuda"):
    model.eval()
    val_loss_sum = 0.0
    num_samples = 0
    count = 0
    stat_sum = {
        "loss_sim_only": 0.0,
        "sim_normal": 0.0,
        "sim_normal_min": 0.0,
        "sim_normal_max": 0.0,
        "sim_normal_std": 0.0,
        "sim_abnormal": 0.0,
        "sim_abnormal_min": 0.0,
        "sim_abnormal_max": 0.0,
        "sim_abnormal_std": 0.0,
        "sim_gap": 0.0,
        "sim_gap_min": 0.0,
        "sim_gap_max": 0.0,
        "sim_gap_std": 0.0,
        "sim_max_normal": 0.0,
        "img_std": 0.0,
        "loss_band": 0.0,
        "loss_margin": 0.0,
        "ratio_below_target": 0.0,
        "ratio_above_ceiling": 0.0,
    }
    with torch.inference_mode():
        for data, _ in dataloader:
            x = data.float().to(device, non_blocking=True)
            img_feats, text_feats = model(x, state=2)
            loss, stats = compute_state2_align_loss(
                img_feats, text_feats,
                s2_margin=s2_margin,
                s2_margin_weight=s2_margin_weight,
                s2_align_target=s2_align_target,
                s2_align_ceiling=s2_align_ceiling,
                s2_band_weight=s2_band_weight,
                s2_min_img_std=s2_min_img_std,
                s2_var_weight=s2_var_weight
            )
            bsz = int(x.size(0))
            val_loss_sum += float(loss.item()) * bsz
            num_samples += bsz
            for k in stat_sum:
                stat_sum[k] += stats[k]
            count += 1
    if num_samples == 0:
        return 0.0, {k: 0.0 for k in stat_sum}
    return val_loss_sum / num_samples, {k: stat_sum[k] / count for k in stat_sum}


def validate_stage3(model, dataloader,
                    s3_topk=8, s3_abnormal_margin=0.0, s3_min_pos=1,
                    s3_max_pos_weight=20.0, s3_enforce_topk=True,
                    s3_cardinality_weight=0.2,
                    s3_target_bd_count=8.0, s3_max_hc_count=0.5,
                    s3_count_temp=0.10,
                    s3_cardinality_hc_weight=1.0, s3_cardinality_bd_weight=1.0,
                    s3_severity_count_temp=1.0,
                    s3_severity_rank_weight=0.0, s3_severity_rank_temp=1.0,
                    s3_severity_rank_scale_floor=1.0, s3_severity_corr_weight=0.0,
                    s3_severity_corr_eps=1e-6,
                    s3_hc_sparsity_weight=0.0, s3_hc_sparsity_budget=5.0, s3_hc_sparsity_temp=2.0,
                    s3_dynamic_k=False, s3_dynamic_min_k=3, s3_dynamic_max_k=8, s3_dynamic_z=0.5,
                    s3_severity_aware=False, s3_sev2k=None, s3_sev2target=None,
                    device="cuda"):
    model.eval()
    val_loss_sum = 0.0
    num_samples = 0
    sum_hc = 0.0
    sum_bd = 0.0
    n_hc = 0
    n_bd = 0
    bd_nonempty = 0
    hc_nonempty = 0
    severity_sums = {0: 0.0, 1: 0.0, 2: 0.0}
    severity_counts = {0: 0, 1: 0, 2: 0}
    with torch.inference_mode():
        for batch in dataloader:
            if bool(s3_severity_aware):
                if len(batch) < 3:
                    raise ValueError("Severity-aware Stage3 expects dataloader batch as (data, label, real_idx).")
                data, label, real_idx = batch[:3]
                real_idx = real_idx.long().to(device, non_blocking=True)
            else:
                data, label = batch[:2]
                real_idx = None
            x = data.float().to(device, non_blocking=True)
            y = label.long().to(device, non_blocking=True)
            image_logits, estimator_logits = model(x, state=3)
            bd_severity_ids = None
            bd_severity_known = None
            sample_sev = None
            sample_sev_known = None
            if bool(s3_severity_aware):
                if not hasattr(dataloader.dataset, "severity_id_by_real_idx"):
                    raise ValueError("Dataset missing severity_id_by_real_idx for severity-aware Stage3.")
                severity_map = dataloader.dataset.severity_id_by_real_idx.to(device=device, dtype=torch.long)
                sample_sev = severity_map[real_idx]
                bd_severity_ids = sample_sev[y == 1]
                if hasattr(dataloader.dataset, "severity_known_by_real_idx"):
                    severity_known_map = dataloader.dataset.severity_known_by_real_idx.to(device=device, dtype=torch.bool)
                    sample_sev_known = severity_known_map[real_idx]
                    bd_severity_known = sample_sev_known[y == 1]
            region_targets, bd_target_counts = build_s3_region_targets(
                image_logits=image_logits.detach(),
                diagnosis_labels=y,
                topk=s3_topk,
                abnormal_margin=s3_abnormal_margin,
                min_pos=s3_min_pos,
                enforce_topk=s3_enforce_topk,
                dynamic_k=s3_dynamic_k,
                dynamic_min_k=s3_dynamic_min_k,
                dynamic_max_k=s3_dynamic_max_k,
                dynamic_z=s3_dynamic_z,
                bd_severity_ids=bd_severity_ids if bool(s3_severity_aware) else None,
                severity_to_k=s3_sev2k if bool(s3_severity_aware) else None,
                return_bd_target_counts=True,
            )
            loss_cp, _ = compute_s3_region_loss(
                estimator_logits=estimator_logits,
                region_targets=region_targets,
                max_pos_weight=s3_max_pos_weight
            )
            loss_card = compute_s3_cardinality_loss(
                estimator_logits=estimator_logits,
                diagnosis_labels=y,
                target_bd_count=s3_target_bd_count,
                max_hc_count=s3_max_hc_count,
                bd_target_counts=bd_target_counts if bool(s3_dynamic_k) else None,
                count_temp=s3_count_temp,
                bd_severity_ids=bd_severity_ids if bool(s3_severity_aware) else None,
                severity_to_target_count=s3_sev2target if bool(s3_severity_aware) else None,
                hc_weight=s3_cardinality_hc_weight,
                bd_weight=s3_cardinality_bd_weight,
            )
            loss_hc_sparse = compute_s3_hc_soft_sparsity_loss(
                estimator_logits=estimator_logits,
                diagnosis_labels=y,
                budget=s3_hc_sparsity_budget,
                temp=s3_hc_sparsity_temp,
            )
            loss_rank = compute_s3_severity_rank_loss(
                estimator_logits=estimator_logits,
                diagnosis_labels=y,
                bd_severity_ids=bd_severity_ids if bool(s3_severity_aware) else None,
                bd_severity_known=bd_severity_known if bool(s3_severity_aware) else None,
                count_temp=s3_severity_count_temp,
                rank_temp=s3_severity_rank_temp,
                scale_floor=s3_severity_rank_scale_floor,
            )
            loss_corr = compute_s3_severity_correlation_loss(
                estimator_logits=estimator_logits,
                diagnosis_labels=y,
                bd_severity_ids=bd_severity_ids if bool(s3_severity_aware) else None,
                bd_severity_known=bd_severity_known if bool(s3_severity_aware) else None,
                count_temp=s3_severity_count_temp,
                eps=s3_severity_corr_eps,
            )
            loss = loss_cp + float(s3_cardinality_weight) * loss_card
            loss = loss + float(s3_severity_rank_weight) * loss_rank
            loss = loss + float(s3_severity_corr_weight) * loss_corr
            loss = loss + float(s3_hc_sparsity_weight) * loss_hc_sparse
            bsz = int(y.size(0))
            val_loss_sum += float(loss.item()) * bsz
            num_samples += bsz

            pred = torch.argmax(estimator_logits, dim=-1)
            hc_mask = (y == 0)
            bd_mask = (y == 1)
            if hc_mask.any():
                hc_count_per_sample = pred[hc_mask].float().sum(dim=1)
                sum_hc += hc_count_per_sample.sum().item()
                n_hc += hc_mask.sum().item()
                hc_nonempty += (hc_count_per_sample > 0).float().sum().item()
            if bd_mask.any():
                bd_count_per_sample = pred[bd_mask].float().sum(dim=1)
                sum_bd += bd_count_per_sample.sum().item()
                n_bd += bd_mask.sum().item()
                bd_nonempty += (bd_count_per_sample > 0).float().sum().item()
                if bool(s3_severity_aware) and sample_sev is not None:
                    bd_sev = sample_sev[bd_mask]
                    if sample_sev_known is not None:
                        bd_known = sample_sev_known[bd_mask]
                    else:
                        bd_known = torch.ones_like(bd_sev, dtype=torch.bool)
                    valid = bd_known & (bd_sev >= 0) & (bd_sev <= 2)
                    for sid in (0, 1, 2):
                        sid_mask = valid & (bd_sev == sid)
                        if sid_mask.any():
                            severity_sums[sid] += bd_count_per_sample[sid_mask].sum().item()
                            severity_counts[sid] += int(sid_mask.sum().item())

    if num_samples == 0:
        stats = {"abn_hc": 0.0, "abn_bd": 0.0, "gap": 0.0, "bd_nonempty_rate": 0.0, "hc_nonempty_rate": 0.0}
        stats.update(compute_s3_severity_monotonic_stats(severity_sums, severity_counts))
        return 0.0, stats
    mean_hc = sum_hc / max(n_hc, 1)
    mean_bd = sum_bd / max(n_bd, 1)
    stats = {
        "abn_hc": mean_hc,
        "abn_bd": mean_bd,
        "gap": mean_bd - mean_hc,
        "bd_nonempty_rate": float(bd_nonempty / max(n_bd, 1)),
        "hc_nonempty_rate": float(hc_nonempty / max(n_hc, 1)),
    }
    stats.update(compute_s3_severity_monotonic_stats(severity_sums, severity_counts))
    return val_loss_sum / num_samples, stats


def default_worker_init_fn():
    return seed_worker
