import contextlib
import gc
import io
import logging
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from optparse import OptionParser
from torch import optim

from BNet_qwen import NLAE
from bd_dataset import BDDataset, normalize_dataset_config
from concept_dataset import aal116_en as concept_bd_dict
from hc_dataset import HCDataset
from logging_utils import log_run_info, setup_logging
from stage_train_qwen_common import (
    collect_abnormal_region_predictions_by_severity,
    compute_s3_severity_rank_loss,
    compute_s3_severity_correlation_loss,
    compute_s3_hc_soft_sparsity_loss,
    compute_s3_severity_monotonic_stats,
    configure_reproducibility,
    cosine_lr_scheduler_with_warmup,
    default_worker_init_fn,
    format_abnormal_region_count_stats,
    make_loader,
    make_torch_generator,
    merge_abnormal_region_count_stats,
    validate_stage14,
)
from train_stage1 import (
    get_s1_monitor_value,
    is_s1_metric_better,
    normalize_s1_early_stop_metric,
)
from train_stage2 import (
    compute_state2_align_loss_stage2_only,
    validate_stage2_local,
)
from train_stage3 import attach_severity_to_datasets
from train_stage4 import (
    get_s4_monitor_value,
    is_s4_metric_better,
    normalize_s4_early_stop_metric,
)


METRIC_KEYS = ["BMAC", "Acc", "AUC", "Sens", "Spec", "F1"]
STAGE2_STAT_KEYS = [
    "loss_sim_only",
    "sim_normal",
    "sim_abnormal",
    "sim_gap",
    "img_std",
    "loss_band",
    "loss_margin",
    "ratio_below_target",
    "ratio_above_ceiling",
]
STAGE3_STAT_KEYS = [
    "abn_hc",
    "abn_bd",
    "gap",
    "bd_nonempty_rate",
    "hc_nonempty_rate",
    "severity_monotonic",
    "severity_mono_score",
    "sev_mild_abn",
    "sev_moderate_abn",
    "sev_severe_abn",
]


@contextlib.contextmanager
def maybe_silent(enabled=True):
    if not enabled:
        yield
        return
    with contextlib.redirect_stdout(io.StringIO()):
        yield


def state_dict_to_cpu(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def load_cpu_state_dict(model, state_dict):
    if state_dict is None:
        raise ValueError("Expected an in-memory state_dict, got None.")
    model.load_state_dict(state_dict)


def set_dataset_return_mode(config, return_index=False, use_standard_ids=False):
    config.return_index = 1 if return_index else 0
    config.use_dataset_standard_ids = 1 if use_standard_ids else 0


def build_nlae(config, device, quiet=True):
    example_tensor = torch.randn(1, 1, 116, 116)
    with maybe_silent(quiet):
        model = NLAE(
            concept_list=concept_bd_dict,
            example_tensor=example_tensor,
            config=config,
            embedding_path=config.emb_path,
        ).to(device)
    return model


def reset_cuda():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def close_loader(loader):
    iterator = getattr(loader, "_iterator", None)
    if iterator is None:
        return
    shutdown_workers = getattr(iterator, "_shutdown_workers", None)
    try:
        if shutdown_workers is not None:
            shutdown_workers()
    except Exception:
        pass
    finally:
        # Persistent DataLoader keeps its iterator (and pin-memory thread) here.
        # Drop the reference explicitly so repeated in-memory searches release FDs.
        loader._iterator = None


def close_loaders(*loaders):
    for loader in loaders:
        close_loader(loader)
    gc.collect()


def fmt_metrics(metrics, keys=METRIC_KEYS):
    return " | ".join(f"{k}={float(metrics.get(k, 0.0)):.4f}" for k in keys)


def summarize_numeric_dicts(items, keys):
    summary = {}
    for key in keys:
        vals = [float(x[key]) for x in items if key in x and x[key] is not None]
        if vals:
            summary[key] = {
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals)),
                "folds": [round(v, 4) for v in vals],
            }
    return summary


def log_numeric_summary(logger, title, items, keys):
    logger.info("")
    logger.info("=== %s ===", title)
    summary = summarize_numeric_dicts(items, keys)
    for key in keys:
        if key not in summary:
            continue
        row = summary[key]
        logger.info(
            "%s: mean=%.4f, std=%.4f, folds=%s",
            key,
            row["mean"],
            row["std"],
            row["folds"],
        )


def make_bddataloaders(config, fold_num, fold_seed, severity=False, quiet=True):
    if not hasattr(config, "dataloader_worker_init_fn"):
        config.dataloader_worker_init_fn = default_worker_init_fn()
    set_dataset_return_mode(config, return_index=severity, use_standard_ids=severity)
    with maybe_silent(quiet):
        trainset = BDDataset(config.data_path, mode="train", flag=fold_num, config=config)
        valset = BDDataset(config.data_path, mode="val", flag=fold_num, config=config)
        testset = BDDataset(config.data_path, mode="test", flag=fold_num, config=config)
        if severity:
            attach_severity_to_datasets(trainset, valset, testset, config)

    train_loader = make_loader(
        trainset,
        config.batch_size,
        True,
        config.num_workers_train,
        True,
        worker_init_fn=config.dataloader_worker_init_fn,
        generator=make_torch_generator(fold_seed),
        pin_memory=bool(config.pin_memory),
        persistent_workers=bool(config.persistent_workers),
        prefetch_factor=config.prefetch_factor,
    )
    val_loader = make_loader(
        valset,
        config.batch_size,
        False,
        config.num_workers_eval,
        False,
        worker_init_fn=config.dataloader_worker_init_fn,
        pin_memory=bool(config.pin_memory),
        persistent_workers=bool(config.persistent_workers),
        prefetch_factor=config.prefetch_factor,
    )
    test_loader = make_loader(
        testset,
        config.batch_size,
        False,
        config.num_workers_eval,
        False,
        worker_init_fn=config.dataloader_worker_init_fn,
        pin_memory=bool(config.pin_memory),
        persistent_workers=bool(config.persistent_workers),
        prefetch_factor=config.prefetch_factor,
    )
    return trainset, valset, testset, train_loader, val_loader, test_loader


def make_hcdataloaders(config, fold_num, fold_seed, quiet=True):
    if not hasattr(config, "dataloader_worker_init_fn"):
        config.dataloader_worker_init_fn = default_worker_init_fn()
    set_dataset_return_mode(config, return_index=False, use_standard_ids=False)
    with maybe_silent(quiet):
        trainset = HCDataset(config.data_path, mode="train", flag=fold_num, config=config)
        valset = HCDataset(config.data_path, mode="val", flag=fold_num, config=config)
        testset = HCDataset(config.data_path, mode="test", flag=fold_num, config=config)

    train_loader = make_loader(
        trainset,
        config.batch_size,
        True,
        config.num_workers_train,
        True,
        worker_init_fn=config.dataloader_worker_init_fn,
        generator=make_torch_generator(fold_seed),
        pin_memory=bool(config.pin_memory),
        persistent_workers=bool(config.persistent_workers),
        prefetch_factor=config.prefetch_factor,
    )
    val_loader = make_loader(
        valset,
        config.batch_size,
        False,
        config.num_workers_eval,
        False,
        worker_init_fn=config.dataloader_worker_init_fn,
        pin_memory=bool(config.pin_memory),
        persistent_workers=bool(config.persistent_workers),
        prefetch_factor=config.prefetch_factor,
    )
    test_loader = make_loader(
        testset,
        config.batch_size,
        False,
        config.num_workers_eval,
        False,
        worker_init_fn=config.dataloader_worker_init_fn,
        pin_memory=bool(config.pin_memory),
        persistent_workers=bool(config.persistent_workers),
        prefetch_factor=config.prefetch_factor,
    )
    return trainset, valset, testset, train_loader, val_loader, test_loader


def run_stage1_for_fold_memory(config, fold_num, logger):
    device = "cuda"
    quiet = bool(int(config.quiet_internal))
    fold_seed = int(config.seed) + int(fold_num)
    with maybe_silent(quiet):
        configure_reproducibility(fold_seed, deterministic_strict=bool(int(config.deterministic_strict)))

    config.flag = fold_num
    config.num_class = 2
    config.fold_seed = fold_seed
    config.unique_name = f"{config.base_unique_name}_stage1_fold{fold_num}"

    _, _, _, train_loader, val_loader, test_loader = make_bddataloaders(
        config, fold_num, fold_seed + 11, severity=False, quiet=quiet
    )
    model = build_nlae(config, device, quiet=quiet)
    optimizer = optim.AdamW(
        [
            {"params": model.get_node_encoder_params(), "lr": config.lr},
            {"params": model.get_classifier_1_params(), "lr": config.lr},
            {"params": model.get_n2g_1_params(), "lr": config.lr},
        ],
        weight_decay=0.01,
    )
    criterion_ce = nn.CrossEntropyLoss().to(device)

    monitor_key = normalize_s1_early_stop_metric(getattr(config, "s1_early_stop_metric", "Acc"))
    monitor_mode = "min" if monitor_key == "val_loss" else "max"
    best_monitor_value = float("inf") if monitor_mode == "min" else float("-inf")
    best_state = None
    best_epoch = 0
    best_test_metrics = {k: 0.0 for k in METRIC_KEYS}
    patience_counter = 0
    min_epoch = int(config.min_epoch_s1)
    patience = int(config.patience_s1)
    max_epoch = int(config.max_epoch_s1)
    stop_epoch = max_epoch
    stop_reason = "reach_max_epoch"

    for epoch in range(max_epoch):
        model.train()
        cosine_lr_scheduler_with_warmup(
            optimizer,
            epoch=epoch,
            warmup_epoch=int(config.warmup_epoch),
            max_epoch=max_epoch,
            min_lr_ratio=float(config.lr_min_ratio),
        )
        for data, label in train_loader:
            x = data.float().to(device, non_blocking=True)
            y = label.long().to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x, state=1)
            loss = criterion_ce(logits, y)
            loss.backward()
            optimizer.step()

        val_loss, val_metrics = validate_stage14(model, val_loader, criterion_ce, state=1, device=device)
        current_monitor_value, _, _ = get_s1_monitor_value(monitor_key, val_loss, val_metrics)
        early_stop_active = (epoch + 1) >= min_epoch
        if early_stop_active and is_s1_metric_better(current_monitor_value, best_monitor_value, monitor_mode):
            best_monitor_value = current_monitor_value
            best_state = state_dict_to_cpu(model)
            _, best_test_metrics = validate_stage14(model, test_loader, criterion_ce, state=1, device=device)
            best_epoch = epoch + 1
            patience_counter = 0
        elif early_stop_active:
            patience_counter += 1
        else:
            patience_counter = 0

        if early_stop_active and patience_counter >= patience:
            stop_epoch = epoch + 1
            stop_reason = "early_stop_patience"
            break

    if best_state is None:
        best_state = state_dict_to_cpu(model)
        _, best_test_metrics = validate_stage14(model, test_loader, criterion_ce, state=1, device=device)
        best_epoch = stop_epoch
        best_monitor_value = float(best_monitor_value) if np.isfinite(best_monitor_value) else 0.0

    logger.info(
        "[Fold%d][Stage1] best_epoch=%d stop_epoch=%d reason=%s best_monitor=%.4f | %s",
        fold_num,
        best_epoch,
        stop_epoch,
        stop_reason,
        best_monitor_value,
        fmt_metrics(best_test_metrics),
    )
    close_loaders(train_loader, val_loader, test_loader)
    del model, optimizer, train_loader, val_loader, test_loader
    reset_cuda()
    return best_state, best_test_metrics


def init_state_for_fold_memory(config, fold_num, logger):
    """
    Stage1 skip control (--skip_stage1 1).

    Instead of diagnosis-pretraining the backbone, build the model under the same
    per-fold reproducibility seed the real Stage1 would use and return its freshly
    initialized weights (random init; the frozen Qwen concept embeddings are still
    loaded). Downstream stages then start from an un-pretrained backbone, isolating
    how much Stage1's diagnosis pretraining contributes to the final pipeline.
    """
    device = "cuda"
    quiet = bool(int(config.quiet_internal))
    fold_seed = int(config.seed) + int(fold_num)
    with maybe_silent(quiet):
        configure_reproducibility(fold_seed, deterministic_strict=bool(int(config.deterministic_strict)))

    config.flag = fold_num
    config.num_class = 2
    config.fold_seed = fold_seed
    config.unique_name = f"{config.base_unique_name}_stage1skip_fold{fold_num}"

    model = build_nlae(config, device, quiet=quiet)
    init_state = state_dict_to_cpu(model)
    logger.info(
        "[Fold%d][Stage1] skipped (--skip_stage1=1): backbone uses random init, no diagnosis pretraining.",
        fold_num,
    )
    del model
    reset_cuda()
    return init_state


def run_stage2_for_fold_memory(config, fold_num, stage1_state, logger):
    device = "cuda"
    quiet = bool(int(config.quiet_internal))
    fold_seed = int(config.seed) + int(fold_num)
    with maybe_silent(quiet):
        configure_reproducibility(fold_seed, deterministic_strict=bool(int(config.deterministic_strict)))

    config.flag = fold_num
    config.num_class = 2
    config.unique_name = f"{config.base_unique_name}_stage2_fold{fold_num}"

    _, _, _, train_loader, val_loader, test_loader = make_hcdataloaders(
        config, fold_num, fold_seed + 22, quiet=quiet
    )
    model = build_nlae(config, device, quiet=quiet)
    load_cpu_state_dict(model, stage1_state)

    freeze_node = bool(int(getattr(config, "s2_freeze_node", 1)))
    if freeze_node:
        for p in model.get_node_encoder_params():
            p.requires_grad = False
        optimizer = optim.AdamW(
            [{"params": model.get_alignment_params(), "lr": config.lr * float(config.s2_align_lr_scale)}],
            weight_decay=0.01,
        )
    else:
        for p in model.get_node_encoder_params():
            p.requires_grad = True
        optimizer = optim.AdamW(
            [
                {"params": model.get_node_encoder_params(), "lr": config.lr * float(config.s2_node_lr_scale)},
                {"params": model.get_alignment_params(), "lr": config.lr * float(config.s2_align_lr_scale)},
            ],
            weight_decay=0.01,
        )

    best_state = None
    best_val_loss = float("inf")
    best_epoch = 0
    patience_counter = 0
    min_epoch = int(config.min_epoch_s2)
    patience = int(config.patience_s2)
    max_epoch = int(config.max_epoch_s2)
    min_delta = float(getattr(config, "s2_earlystop_min_delta", 1e-4))
    use_grad_clip = bool(int(getattr(config, "s2_use_grad_clip", 0)))
    stop_epoch = max_epoch
    stop_reason = "reach_max_epoch"

    for epoch in range(max_epoch):
        model.train()
        if freeze_node:
            model.node_encoder.eval()
        cosine_lr_scheduler_with_warmup(
            optimizer,
            epoch=epoch,
            warmup_epoch=int(config.warmup_epoch),
            max_epoch=max_epoch,
            min_lr_ratio=float(config.lr_min_ratio),
        )
        for data, _ in train_loader:
            x = data.float().to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            img_feats, text_feats = model(x, state=2)
            loss, _ = compute_state2_align_loss_stage2_only(
                img_feats,
                text_feats,
                s2_margin=float(config.s2_margin),
                s2_margin_weight=float(config.s2_margin_weight),
                s2_align_target=float(config.s2_align_target),
                s2_align_ceiling=float(config.s2_align_ceiling),
                s2_band_weight=float(config.s2_band_weight),
            )
            loss.backward()
            if use_grad_clip:
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(config.max_grad_norm))
            optimizer.step()

        val_loss, _ = validate_stage2_local(
            model,
            val_loader,
            s2_margin=float(config.s2_margin),
            s2_margin_weight=float(config.s2_margin_weight),
            s2_align_target=float(config.s2_align_target),
            s2_align_ceiling=float(config.s2_align_ceiling),
            s2_band_weight=float(config.s2_band_weight),
            device=device,
        )
        early_stop_active = (epoch + 1) >= min_epoch
        if early_stop_active and val_loss < (best_val_loss - min_delta):
            best_val_loss = val_loss
            best_state = state_dict_to_cpu(model)
            best_epoch = epoch + 1
            patience_counter = 0
        elif early_stop_active:
            patience_counter += 1
        else:
            patience_counter = 0

        if early_stop_active and patience_counter >= patience:
            stop_epoch = epoch + 1
            stop_reason = "early_stop_patience"
            break

    if best_state is None:
        best_state = state_dict_to_cpu(model)
        best_epoch = stop_epoch
        best_val_loss, _ = validate_stage2_local(
            model,
            val_loader,
            s2_margin=float(config.s2_margin),
            s2_margin_weight=float(config.s2_margin_weight),
            s2_align_target=float(config.s2_align_target),
            s2_align_ceiling=float(config.s2_align_ceiling),
            s2_band_weight=float(config.s2_band_weight),
            device=device,
        )

    load_cpu_state_dict(model, best_state)
    _, best_test_stats = validate_stage2_local(
        model,
        test_loader,
        s2_margin=float(config.s2_margin),
        s2_margin_weight=float(config.s2_margin_weight),
        s2_align_target=float(config.s2_align_target),
        s2_align_ceiling=float(config.s2_align_ceiling),
        s2_band_weight=float(config.s2_band_weight),
        device=device,
    )
    logger.info(
        "[Fold%d][Stage2] best_epoch=%d stop_epoch=%d reason=%s best_val_loss=%.4f | "
        "loss_sim_only=%.4f simN=%.4f simA=%.4f gap=%.4f img_std=%.4f",
        fold_num,
        best_epoch,
        stop_epoch,
        stop_reason,
        best_val_loss,
        best_test_stats["loss_sim_only"],
        best_test_stats["sim_normal"],
        best_test_stats["sim_abnormal"],
        best_test_stats["sim_gap"],
        best_test_stats["img_std"],
    )
    close_loaders(train_loader, val_loader, test_loader)
    del model, optimizer, train_loader, val_loader, test_loader
    reset_cuda()
    return best_state, best_test_stats


def run_stage2_placebo_diag_for_fold_memory(config, fold_num, stage1_state, logger):
    """
    Placebo Stage2 control (--s2_placebo_diag 1).

    Instead of HC-only image-text alignment, keep fine-tuning the node_encoder with the
    SAME diagnosis CrossEntropy objective as Stage1, under Stage2's epoch budget and
    Stage2's reduced node learning rate. This isolates whether any benefit of the real
    Stage2 comes from the alignment objective specifically, or merely from extra
    node_encoder fine-tuning. The classifier heads trained here are discarded downstream;
    only the node_encoder weights are carried into Stage3.
    """
    device = "cuda"
    quiet = bool(int(config.quiet_internal))
    fold_seed = int(config.seed) + int(fold_num)
    with maybe_silent(quiet):
        configure_reproducibility(fold_seed, deterministic_strict=bool(int(config.deterministic_strict)))

    config.flag = fold_num
    config.num_class = 2
    config.unique_name = f"{config.base_unique_name}_stage2placebo_fold{fold_num}"

    _, _, _, train_loader, val_loader, test_loader = make_bddataloaders(
        config, fold_num, fold_seed + 22, severity=False, quiet=quiet
    )
    model = build_nlae(config, device, quiet=quiet)
    load_cpu_state_dict(model, stage1_state)

    # node_encoder at Stage2's reduced lr; the diagnosis heads occupy the second group at
    # Stage2's alignment lr scale so the optimizer budget mirrors the real Stage2.
    optimizer = optim.AdamW(
        [
            {"params": model.get_node_encoder_params(), "lr": config.lr * float(config.s2_node_lr_scale)},
            {"params": model.get_n2g_1_params(), "lr": config.lr * float(config.s2_align_lr_scale)},
            {"params": model.get_classifier_1_params(), "lr": config.lr * float(config.s2_align_lr_scale)},
        ],
        weight_decay=0.01,
    )
    criterion_ce = nn.CrossEntropyLoss().to(device)

    monitor_key = normalize_s1_early_stop_metric(getattr(config, "s1_early_stop_metric", "Acc"))
    monitor_mode = "min" if monitor_key == "val_loss" else "max"
    best_monitor_value = float("inf") if monitor_mode == "min" else float("-inf")
    best_state = None
    best_epoch = 0
    best_test_metrics = {k: 0.0 for k in METRIC_KEYS}
    patience_counter = 0
    min_epoch = int(config.min_epoch_s2)
    patience = int(config.patience_s2)
    max_epoch = int(config.max_epoch_s2)
    stop_epoch = max_epoch
    stop_reason = "reach_max_epoch"

    for epoch in range(max_epoch):
        model.train()
        cosine_lr_scheduler_with_warmup(
            optimizer,
            epoch=epoch,
            warmup_epoch=int(config.warmup_epoch),
            max_epoch=max_epoch,
            min_lr_ratio=float(config.lr_min_ratio),
        )
        for data, label in train_loader:
            x = data.float().to(device, non_blocking=True)
            y = label.long().to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x, state=1)
            loss = criterion_ce(logits, y)
            loss.backward()
            optimizer.step()

        val_loss, val_metrics = validate_stage14(model, val_loader, criterion_ce, state=1, device=device)
        current_monitor_value, _, _ = get_s1_monitor_value(monitor_key, val_loss, val_metrics)
        early_stop_active = (epoch + 1) >= min_epoch
        if early_stop_active and is_s1_metric_better(current_monitor_value, best_monitor_value, monitor_mode):
            best_monitor_value = current_monitor_value
            best_state = state_dict_to_cpu(model)
            _, best_test_metrics = validate_stage14(model, test_loader, criterion_ce, state=1, device=device)
            best_epoch = epoch + 1
            patience_counter = 0
        elif early_stop_active:
            patience_counter += 1
        else:
            patience_counter = 0

        if early_stop_active and patience_counter >= patience:
            stop_epoch = epoch + 1
            stop_reason = "early_stop_patience"
            break

    if best_state is None:
        best_state = state_dict_to_cpu(model)
        _, best_test_metrics = validate_stage14(model, test_loader, criterion_ce, state=1, device=device)
        best_epoch = stop_epoch
        best_monitor_value = float(best_monitor_value) if np.isfinite(best_monitor_value) else 0.0

    logger.info(
        "[Fold%d][Stage2-Placebo(diag)] best_epoch=%d stop_epoch=%d reason=%s best_monitor=%.4f | %s",
        fold_num,
        best_epoch,
        stop_epoch,
        stop_reason,
        best_monitor_value,
        fmt_metrics(best_test_metrics),
    )
    close_loaders(train_loader, val_loader, test_loader)
    del model, optimizer, train_loader, val_loader, test_loader
    reset_cuda()
    return best_state, best_test_metrics


def estimator_abnormal_probs(estimator_logits):
    if estimator_logits.ndim != 3 or estimator_logits.size(-1) != 2:
        raise ValueError(f"Expected estimator logits with shape (B, N, 2), got {tuple(estimator_logits.shape)}")
    return F.softmax(estimator_logits, dim=-1)[..., 1]


def compute_stage3_learnable_vector_loss(
    config,
    estimator_logits,
    diagnosis_logits,
    diagnosis_labels,
    bd_severity_ids,
    bd_severity_known,
):
    abnormal_probs = estimator_abnormal_probs(estimator_logits)
    loss_diag = F.cross_entropy(diagnosis_logits, diagnosis_labels)
    loss_binary = (abnormal_probs * (1.0 - abnormal_probs)).mean()
    loss_hc_sparse = compute_s3_hc_soft_sparsity_loss(
        estimator_logits=estimator_logits,
        diagnosis_labels=diagnosis_labels,
        budget=float(config.s3_hc_sparsity_budget),
        temp=float(config.s3_hc_sparsity_temp),
    )
    loss_rank = compute_s3_severity_rank_loss(
        estimator_logits=estimator_logits,
        diagnosis_labels=diagnosis_labels,
        bd_severity_ids=bd_severity_ids,
        bd_severity_known=bd_severity_known,
        count_temp=float(config.s3_severity_count_temp),
        rank_temp=float(config.s3_severity_rank_temp),
        scale_floor=float(config.s3_severity_rank_scale_floor),
    )
    loss_corr = compute_s3_severity_correlation_loss(
        estimator_logits=estimator_logits,
        diagnosis_labels=diagnosis_labels,
        bd_severity_ids=bd_severity_ids,
        bd_severity_known=bd_severity_known,
        count_temp=float(config.s3_severity_count_temp),
        eps=float(getattr(config, "s3_severity_corr_eps", 1e-6)),
    )
    loss = float(config.s3_diag_weight) * loss_diag
    loss = loss + float(config.s3_binary_weight) * loss_binary
    loss = loss + float(config.s3_severity_rank_weight) * loss_rank
    loss = loss + float(getattr(config, "s3_severity_corr_weight", 0.0)) * loss_corr
    loss = loss + float(config.s3_hc_sparsity_weight) * loss_hc_sparse
    return loss


def validate_stage3_learnable_vector(
    model,
    diagnosis_head,
    dataloader,
    config,
    device,
    is_severity_aware,
):
    model.eval()
    diagnosis_head.eval()
    val_loss_sum = 0.0
    num_samples = 0
    count_sums = {0: 0.0, 1: 0.0}
    class_counts = {0: 0, 1: 0}
    nonempty_counts = {0: 0, 1: 0}
    severity_sums = {0: 0.0, 1: 0.0, 2: 0.0}
    severity_counts = {0: 0, 1: 0, 2: 0}

    with torch.inference_mode():
        for batch in dataloader:
            data, label = batch[:2]
            real_idx = batch[2].long().to(device, non_blocking=True) if is_severity_aware else None
            x = data.float().to(device, non_blocking=True)
            y = label.long().to(device, non_blocking=True)
            estimator_logits = model(x, state=5)
            abnormal_probs = estimator_abnormal_probs(estimator_logits)
            diagnosis_logits = diagnosis_head(abnormal_probs)

            bd_severity_ids = None
            bd_severity_known = None
            sample_severity = None
            sample_severity_known = None
            if is_severity_aware:
                sample_severity = dataloader.dataset.severity_id_by_real_idx.to(device)[real_idx]
                bd_severity_ids = sample_severity[y == 1]
                if hasattr(dataloader.dataset, "severity_known_by_real_idx"):
                    sample_severity_known = dataloader.dataset.severity_known_by_real_idx.to(device)[real_idx]
                    bd_severity_known = sample_severity_known[y == 1]

            loss = compute_stage3_learnable_vector_loss(
                config=config,
                estimator_logits=estimator_logits,
                diagnosis_logits=diagnosis_logits,
                diagnosis_labels=y,
                bd_severity_ids=bd_severity_ids,
                bd_severity_known=bd_severity_known,
            )
            bsz = int(y.size(0))
            val_loss_sum += float(loss.item()) * bsz
            num_samples += bsz

            abnormal_count = (abnormal_probs >= 0.5).float().sum(dim=1)
            for class_id in (0, 1):
                mask = y == class_id
                if mask.any():
                    class_counts[class_id] += int(mask.sum().item())
                    count_sums[class_id] += float(abnormal_count[mask].sum().item())
                    nonempty_counts[class_id] += int((abnormal_count[mask] > 0).sum().item())
            if is_severity_aware and sample_severity is not None:
                case_mask = y == 1
                case_severity = sample_severity[case_mask]
                case_count = abnormal_count[case_mask]
                known = (
                    sample_severity_known[case_mask]
                    if sample_severity_known is not None
                    else torch.ones_like(case_severity, dtype=torch.bool)
                )
                for severity_id in (0, 1, 2):
                    mask = known & (case_severity == severity_id)
                    if mask.any():
                        severity_sums[severity_id] += float(case_count[mask].sum().item())
                        severity_counts[severity_id] += int(mask.sum().item())

    mean_hc = count_sums[0] / max(class_counts[0], 1)
    mean_case = count_sums[1] / max(class_counts[1], 1)
    stats = {
        "abn_hc": mean_hc,
        "abn_bd": mean_case,
        "gap": mean_case - mean_hc,
        "bd_nonempty_rate": nonempty_counts[1] / max(class_counts[1], 1),
        "hc_nonempty_rate": nonempty_counts[0] / max(class_counts[0], 1),
    }
    stats.update(compute_s3_severity_monotonic_stats(severity_sums, severity_counts))
    return val_loss_sum / max(num_samples, 1), stats


def run_stage3_for_fold_memory(config, fold_num, stage2_state, logger):
    device = "cuda"
    quiet = bool(int(config.quiet_internal))
    case_group = getattr(config, "case_group", "BD")
    fold_seed = int(config.seed) + int(fold_num)
    with maybe_silent(quiet):
        configure_reproducibility(fold_seed, deterministic_strict=bool(int(config.deterministic_strict)))

    config.flag = fold_num
    config.num_class = 2
    config.unique_name = f"{config.base_unique_name}_stage3_fold{fold_num}"
    is_severity_aware = bool(int(getattr(config, "s3_use_severity", 0)))

    trainset, _, testset, train_loader, val_loader, test_loader = make_bddataloaders(
        config, fold_num, fold_seed + 33, severity=is_severity_aware, quiet=quiet
    )
    model = build_nlae(config, device, quiet=quiet)
    load_cpu_state_dict(model, stage2_state)

    # The estimator produces one learnable abnormal probability per region and sample.
    # This auxiliary head supplies diagnosis-level supervision without hard region labels.
    estimator_diagnosis_head = nn.Sequential(
        nn.Linear(model.num_nodes, 32),
        nn.LeakyReLU(negative_slope=0.33),
        nn.Dropout(0.2),
        nn.Linear(32, 2),
    ).to(device)

    optimizer = optim.AdamW(
        [
            {"params": model.get_node_encoder_params(), "lr": config.lr * float(config.s3_node_lr_scale)},
            {"params": model.get_estimator_params(), "lr": config.lr * float(config.s3_estimator_lr_scale)},
            {"params": estimator_diagnosis_head.parameters(), "lr": config.lr * float(config.s3_estimator_lr_scale)},
        ],
        weight_decay=0.01,
    )

    severity_map_device = (
        trainset.severity_id_by_real_idx.to(device=device, dtype=torch.long)
        if is_severity_aware else None
    )
    severity_known_map_device = (
        trainset.severity_known_by_real_idx.to(device=device, dtype=torch.bool)
        if is_severity_aware and hasattr(trainset, "severity_known_by_real_idx") else None
    )
    logger.info(
        "[Fold%d][Stage3] Learnable abnormal vector enabled | shape=Bx%d diag_w=%.4g binary_w=%.4g",
        fold_num,
        model.num_nodes,
        float(config.s3_diag_weight),
        float(config.s3_binary_weight),
    )
    best_state = None
    best_aux_state = None
    best_bd_nonempty = float("-inf")
    best_gap = float("-inf")
    best_severity_monotonic = float("-inf")
    best_severity_mono_score = float("-inf")
    best_val_loss = float("inf")
    best_epoch = 0
    best_test_stats = {
        "abn_hc": 0.0,
        "abn_bd": 0.0,
        "gap": 0.0,
        "bd_nonempty_rate": 0.0,
        "hc_nonempty_rate": 0.0,
        "severity_monotonic": 0.0,
        "severity_mono_score": 0.0,
        "sev_mild_abn": 0.0,
        "sev_moderate_abn": 0.0,
        "sev_severe_abn": 0.0,
    }
    patience_counter = 0
    min_epoch = int(config.s3_min_epoch)
    patience = int(config.patience_s3)
    max_epoch = int(config.max_epoch_s3)
    stop_epoch = max_epoch
    stop_reason = "reach_max_epoch"

    for epoch in range(max_epoch):
        model.train()
        estimator_diagnosis_head.train()
        cosine_lr_scheduler_with_warmup(
            optimizer,
            epoch=epoch,
            warmup_epoch=int(config.warmup_epoch),
            max_epoch=max_epoch,
            min_lr_ratio=float(config.lr_min_ratio),
        )
        for batch in train_loader:
            if is_severity_aware:
                data, label, real_idx = batch[:3]
                real_idx = real_idx.long().to(device, non_blocking=True)
            else:
                data, label = batch[:2]
                real_idx = None
            x = data.float().to(device, non_blocking=True)
            y = label.long().to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            estimator_logits = model(x, state=5)
            abnormal_probs = estimator_abnormal_probs(estimator_logits)
            diagnosis_logits = estimator_diagnosis_head(abnormal_probs)
            bd_severity_ids = None
            bd_severity_known = None
            if is_severity_aware:
                sample_severity = severity_map_device[real_idx]
                bd_severity_ids = sample_severity[y == 1]
                if severity_known_map_device is not None:
                    sample_severity_known = severity_known_map_device[real_idx]
                    bd_severity_known = sample_severity_known[y == 1]

            loss = compute_stage3_learnable_vector_loss(
                config=config,
                estimator_logits=estimator_logits,
                diagnosis_logits=diagnosis_logits,
                diagnosis_labels=y,
                bd_severity_ids=bd_severity_ids if is_severity_aware else None,
                bd_severity_known=bd_severity_known if is_severity_aware else None,
            )
            loss.backward()
            optimizer.step()

        val_loss, val_stats = validate_stage3_learnable_vector(
            model=model,
            diagnosis_head=estimator_diagnosis_head,
            dataloader=val_loader,
            config=config,
            device=device,
            is_severity_aware=is_severity_aware,
        )
        gap = val_stats["gap"]
        bd_nonempty = float(val_stats.get("bd_nonempty_rate", 0.0))
        severity_monotonic = float(val_stats.get("severity_monotonic", 0.0))
        severity_mono_score = float(val_stats.get("severity_mono_score", 0.0))
        early_stop_active = (epoch + 1) >= min_epoch
        better_nonempty = bd_nonempty > best_bd_nonempty + 1e-6
        tie_nonempty = abs(bd_nonempty - best_bd_nonempty) <= 1e-6
        better_gap = tie_nonempty and gap > best_gap + 1e-6
        tie_gap = tie_nonempty and abs(gap - best_gap) <= 1e-6
        better_mono = tie_gap and severity_monotonic > best_severity_monotonic + 1e-6
        tie_mono = tie_gap and abs(severity_monotonic - best_severity_monotonic) <= 1e-6
        better_mono_score = tie_mono and severity_mono_score > best_severity_mono_score + 1e-6
        tie_mono_score = tie_mono and abs(severity_mono_score - best_severity_mono_score) <= 1e-6
        better_loss = tie_mono_score and val_loss < best_val_loss
        is_new_best = better_nonempty or better_gap or better_mono or better_mono_score or better_loss

        if early_stop_active and is_new_best:
            best_bd_nonempty = bd_nonempty
            best_gap = gap
            best_severity_monotonic = severity_monotonic
            best_severity_mono_score = severity_mono_score
            best_val_loss = val_loss
            best_state = state_dict_to_cpu(model)
            best_aux_state = state_dict_to_cpu(estimator_diagnosis_head)
            _, best_test_stats = validate_stage3_learnable_vector(
                model=model,
                diagnosis_head=estimator_diagnosis_head,
                dataloader=test_loader,
                config=config,
                device=device,
                is_severity_aware=is_severity_aware,
            )
            best_epoch = epoch + 1
            patience_counter = 0
        elif early_stop_active:
            patience_counter += 1
        else:
            patience_counter = 0

        if early_stop_active and patience_counter >= patience:
            stop_epoch = epoch + 1
            stop_reason = "early_stop_patience"
            break

    if best_state is None:
        best_state = state_dict_to_cpu(model)
        best_aux_state = state_dict_to_cpu(estimator_diagnosis_head)
        _, best_test_stats = validate_stage3_learnable_vector(
            model=model,
            diagnosis_head=estimator_diagnosis_head,
            dataloader=test_loader,
            config=config,
            device=device,
            is_severity_aware=is_severity_aware,
        )
        best_epoch = stop_epoch

    load_cpu_state_dict(model, best_state)
    severity_abn_stats = None
    if is_severity_aware and bool(int(getattr(config, "s3_report_severity_abnormal_stats", 1))):
        severity_abn_stats = collect_abnormal_region_predictions_by_severity(
            model=model,
            dataloader=test_loader,
            device=device,
            severity_id_by_real_idx=testset.severity_id_by_real_idx,
            severity_known_by_real_idx=getattr(testset, "severity_known_by_real_idx", None),
            output_csv_path=None,
            concept_keys=getattr(model, "concept_keys", None),
        )
    best_test_stats["severity_abnormal_region_stats"] = severity_abn_stats
    best_test_stats["severity_abnormal_region_csv"] = ""
    best_test_stats["s3aux_state_dict"] = best_aux_state

    logger.info(
        "[Fold%d][Stage3] best_epoch=%d stop_epoch=%d reason=%s | "
        "HC=%.2f %s=%.2f gap=%.2f %sNonEmpty=%.2f HCNonEmpty=%.2f "
        "severity=%.2f/%.2f/%.2f mono=%.0f",
        fold_num,
        best_epoch,
        stop_epoch,
        stop_reason,
        best_test_stats.get("abn_hc", 0.0),
        case_group,
        best_test_stats.get("abn_bd", 0.0),
        best_test_stats.get("gap", 0.0),
        case_group,
        best_test_stats.get("bd_nonempty_rate", 0.0),
        best_test_stats.get("hc_nonempty_rate", 0.0),
        best_test_stats.get("sev_mild_abn", 0.0),
        best_test_stats.get("sev_moderate_abn", 0.0),
        best_test_stats.get("sev_severe_abn", 0.0),
        best_test_stats.get("severity_monotonic", 0.0),
    )
    close_loaders(train_loader, val_loader, test_loader)
    del model, estimator_diagnosis_head, optimizer, train_loader, val_loader, test_loader
    reset_cuda()
    return best_state, best_test_stats


def run_stage4_for_fold_memory(config, fold_num, stage3_state, logger):
    device = "cuda"
    quiet = bool(int(config.quiet_internal))
    case_group = getattr(config, "case_group", "BD")
    fold_seed = int(config.seed) + int(fold_num)
    with maybe_silent(quiet):
        configure_reproducibility(fold_seed, deterministic_strict=bool(int(config.deterministic_strict)))

    config.flag = fold_num
    config.num_class = 2
    config.fold_seed = fold_seed
    config.unique_name = f"{config.base_unique_name}_stage4_fold{fold_num}"
    enable_abnormal_report = bool(int(getattr(config, "s4_predict_abnormal_regions", 1)))
    old_s3_severity_csv = getattr(config, "s3_severity_csv", None)
    old_s3_unknown_sev_as = getattr(config, "s3_unknown_sev_as", None)
    if enable_abnormal_report:
        config.s3_severity_csv = getattr(config, "s4_severity_csv", config.s3_severity_csv)
        config.s3_unknown_sev_as = getattr(config, "s4_unknown_sev_as", config.s3_unknown_sev_as)

    try:
        _, _, testset, train_loader, val_loader, test_loader = make_bddataloaders(
            config, fold_num, fold_seed + 44, severity=enable_abnormal_report, quiet=quiet
        )
    finally:
        if enable_abnormal_report:
            config.s3_severity_csv = old_s3_severity_csv
            config.s3_unknown_sev_as = old_s3_unknown_sev_as
    model = build_nlae(config, device, quiet=quiet)
    load_cpu_state_dict(model, stage3_state)

    stage3_severity_abn_stats = None
    if enable_abnormal_report and bool(int(getattr(config, "s4_report_stage3_abnormal_regions", 0))):
        stage3_severity_abn_stats = collect_abnormal_region_predictions_by_severity(
            model=model,
            dataloader=test_loader,
            device=device,
            severity_id_by_real_idx=testset.severity_id_by_real_idx,
            severity_known_by_real_idx=getattr(testset, "severity_known_by_real_idx", None),
            output_csv_path=None,
            concept_keys=getattr(model, "concept_keys", None),
        )

    optimizer = optim.AdamW(
        [
            {"params": model.get_node_encoder_params(), "lr": config.lr * float(config.s4_node_lr_scale)},
            {"params": model.get_n2g_4_params(), "lr": config.lr},
            {"params": model.get_classifier_4_params(), "lr": config.lr},
        ],
        weight_decay=0.01,
    )
    criterion_ce = nn.CrossEntropyLoss().to(device)
    monitor_key = normalize_s4_early_stop_metric(config.s4_early_stop_metric)
    monitor_mode = "min" if monitor_key == "val_loss" else "max"
    best_monitor_value = float("inf") if monitor_mode == "min" else float("-inf")
    best_state = None
    best_epoch = 0
    best_test_metrics = {k: 0.0 for k in METRIC_KEYS}
    patience_counter = 0
    min_epoch = int(config.s4_min_epoch)
    patience = int(config.patience_s4)
    max_epoch = int(config.max_epoch_s4)
    stop_epoch = max_epoch
    stop_reason = "reach_max_epoch"

    for epoch in range(max_epoch):
        model.train()
        cosine_lr_scheduler_with_warmup(
            optimizer,
            epoch=epoch,
            warmup_epoch=int(config.warmup_epoch),
            max_epoch=max_epoch,
            min_lr_ratio=float(config.lr_min_ratio),
        )
        for batch in train_loader:
            data, label = batch[:2]
            x = data.float().to(device, non_blocking=True)
            y = label.long().to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x, state=4)
            loss = criterion_ce(logits, y)
            loss.backward()
            optimizer.step()

        val_loss, val_metrics = validate_stage14(model, val_loader, criterion_ce, state=4, device=device)
        current_monitor_value, _, _ = get_s4_monitor_value(monitor_key, val_loss, val_metrics)
        early_stop_active = (epoch + 1) >= min_epoch
        if early_stop_active and is_s4_metric_better(current_monitor_value, best_monitor_value, monitor_mode):
            best_monitor_value = current_monitor_value
            best_state = state_dict_to_cpu(model)
            _, best_test_metrics = validate_stage14(model, test_loader, criterion_ce, state=4, device=device)
            best_epoch = epoch + 1
            patience_counter = 0
        elif early_stop_active:
            patience_counter += 1
        else:
            patience_counter = 0

        if early_stop_active and patience_counter >= patience:
            stop_epoch = epoch + 1
            stop_reason = "early_stop_patience"
            break

    if best_state is None:
        best_state = state_dict_to_cpu(model)
        _, best_test_metrics = validate_stage14(model, test_loader, criterion_ce, state=4, device=device)
        best_epoch = stop_epoch
        best_monitor_value = float(best_monitor_value) if np.isfinite(best_monitor_value) else 0.0

    load_cpu_state_dict(model, best_state)
    stage4_severity_abn_stats = None
    if enable_abnormal_report:
        stage4_severity_abn_stats = collect_abnormal_region_predictions_by_severity(
            model=model,
            dataloader=test_loader,
            device=device,
            severity_id_by_real_idx=testset.severity_id_by_real_idx,
            severity_known_by_real_idx=getattr(testset, "severity_known_by_real_idx", None),
            output_csv_path=None,
            concept_keys=getattr(model, "concept_keys", None),
        )
    best_test_metrics["stage3_severity_abnormal_region_stats"] = stage3_severity_abn_stats
    best_test_metrics["stage3_severity_abnormal_region_csv"] = ""
    best_test_metrics["stage4_severity_abnormal_region_stats"] = stage4_severity_abn_stats
    best_test_metrics["stage4_severity_abnormal_region_csv"] = ""

    logger.info(
        "[Fold%d][Stage4] best_epoch=%d stop_epoch=%d reason=%s best_monitor=%.4f | %s",
        fold_num,
        best_epoch,
        stop_epoch,
        stop_reason,
        best_monitor_value,
        fmt_metrics(best_test_metrics),
    )
    close_loaders(train_loader, val_loader, test_loader)
    del model, optimizer, train_loader, val_loader, test_loader
    reset_cuda()
    return best_state, best_test_metrics


def build_parser():
    parser = OptionParser()
    parser.add_option("--gpu", dest="gpu", default="0", type="str")
    parser.add_option("--seed", dest="seed", default=0, type="int")
    parser.add_option("--deterministic_strict", dest="deterministic_strict", default=1, type="int")
    parser.add_option("--dataset", dest="dataset", default="bddataset", type="str")
    parser.add_option("--diagnosis_task", dest="diagnosis_task", default="BD", type="str")
    parser.add_option("--dataset_prefix", dest="dataset_prefix", default="", type="str")
    
    parser.add_option("--aal_npz_split_by_site", dest="aal_npz_split_by_site", default=-1, type="int")
    parser.add_option("--data-path", dest="data_path", default="/path/to/private_dataset/", type="str")
    parser.add_option("--cp_path", dest="cp_path", default="./checkpoint/", type="str")
    parser.add_option("--unique_name", dest="unique_name", default="NLAE_Stage1234_InMemory", type="str")
    parser.add_option("--prev_unique_name", dest="prev_unique_name", default="", type="str")
    parser.add_option("--emb_path", dest="emb_path", default="./qwen3_brain_embeddings.pt", type="str")
    parser.add_option("--init_ckpt", dest="init_ckpt", default="", type="str")
    parser.add_option("--batch_size", dest="batch_size", default=16, type="int")
    parser.add_option("--lr", dest="lr", default=0.0001, type="float")
    parser.add_option("--warmup_epoch", dest="warmup_epoch", default=5, type="int")
    parser.add_option("--lr_min_ratio", dest="lr_min_ratio", default=0.1, type="float")
    parser.add_option("--max_grad_norm", dest="max_grad_norm", default=3.0, type="float")
    parser.add_option("--num_workers_train", dest="num_workers_train", default=0, type="int")
    parser.add_option("--num_workers_eval", dest="num_workers_eval", default=0, type="int")
    parser.add_option("--pin_memory", dest="pin_memory", default=0, type="int")
    parser.add_option("--persistent_workers", dest="persistent_workers", default=0, type="int")
    parser.add_option("--prefetch_factor", dest="prefetch_factor", default=2, type="int")
    parser.add_option("--num_folds", dest="num_folds", default=5, type="int")
    parser.add_option("--fold_start", dest="fold_start", default=0, type="int")
    # Ablation switches for the stage pipeline (default 0 = full S1->S2->S3->S4).
    parser.add_option("--skip_stage1", dest="skip_stage1", default=0, type="int")
    parser.add_option("--skip_stage2", dest="skip_stage2", default=0, type="int")
    parser.add_option("--skip_stage3", dest="skip_stage3", default=0, type="int")
    parser.add_option("--s2_placebo_diag", dest="s2_placebo_diag", default=0, type="int")
    # Dump the final Stage4 state_dict per fold to disk (for post-hoc analysis, e.g. faithfulness).
    # The dumped state_dict is the full NLAE model (node_encoder + concept_estimator + heads),
    # so one file per fold supports both the estimator ranking (state=5) and diagnosis (state=4).
    parser.add_option("--dump_stage4_ckpt", dest="dump_stage4_ckpt", default=0, type="int")
    parser.add_option("--ckpt_dump_dir", dest="ckpt_dump_dir", default="", type="str")
    parser.add_option("--log_dir", dest="log_dir", default="./logs_stage1234", type="str")
    parser.add_option("--log_file", dest="log_file", default="", type="str")
    parser.add_option("--log_level", dest="log_level", default="INFO", type="str")
    parser.add_option("--log_capture_stdio", dest="log_capture_stdio", default=1, type="int")
    parser.add_option("--quiet_internal", dest="quiet_internal", default=1, type="int")

    parser.add_option("--max_epoch_s1", dest="max_epoch_s1", default=100, type="int")
    parser.add_option("--min_epoch_s1", dest="min_epoch_s1", default=10, type="int")
    parser.add_option("--patience_s1", dest="patience_s1", default=33, type="int")
    parser.add_option("--s1_early_stop_metric", dest="s1_early_stop_metric", default="Acc", type="str")
    parser.add_option("--diag_label_smoothing", dest="diag_label_smoothing", default=0.02, type="float")
    parser.add_option("--diag_max_class_weight", dest="diag_max_class_weight", default=5.0, type="float")
    parser.add_option("--diag_use_class_weight", dest="diag_use_class_weight", default=1, type="int")
    parser.add_option("--diag_weight_activate_ratio", dest="diag_weight_activate_ratio", default=1.15, type="float")

    parser.add_option("--max_epoch_s2", dest="max_epoch_s2", default=100, type="int")
    parser.add_option("--min_epoch_s2", dest="min_epoch_s2", default=10, type="int")
    parser.add_option("--patience_s2", dest="patience_s2", default=10, type="int")
    parser.add_option("--s2_earlystop_min_delta", dest="s2_earlystop_min_delta", default=4e-4, type="float")
    parser.add_option("--s2_use_grad_clip", dest="s2_use_grad_clip", default=0, type="int")
    parser.add_option("--s2_log_grad_norm", dest="s2_log_grad_norm", default=0, type="int")
    parser.add_option("--s2_margin", dest="s2_margin", default=0.20, type="float")
    parser.add_option("--s2_margin_weight", dest="s2_margin_weight", default=0.5, type="float")
    parser.add_option("--s2_align_target", dest="s2_align_target", default=0.82, type="float")
    parser.add_option("--s2_align_ceiling", dest="s2_align_ceiling", default=0.88, type="float")
    parser.add_option("--s2_band_weight", dest="s2_band_weight", default=1.0, type="float")
    parser.add_option("--s2_min_img_std", dest="s2_min_img_std", default=0.03, type="float")
    parser.add_option("--s2_var_weight", dest="s2_var_weight", default=0.1, type="float")
    parser.add_option("--s2_stop_min_sim_normal", dest="s2_stop_min_sim_normal", default=0.82, type="float")
    parser.add_option("--s2_stop_max_sim_normal", dest="s2_stop_max_sim_normal", default=0.88, type="float")
    parser.add_option("--s2_stop_min_gap", dest="s2_stop_min_gap", default=0.20, type="float")
    parser.add_option("--s2_stop_min_img_std", dest="s2_stop_min_img_std", default=0.03, type="float")
    parser.add_option("--s2_good_required_epochs", dest="s2_good_required_epochs", default=3, type="int")
    parser.add_option("--s2_freeze_node", dest="s2_freeze_node", default=0, type="int")
    parser.add_option("--s2_node_lr_scale", dest="s2_node_lr_scale", default=0.10, type="float")
    parser.add_option("--s2_align_lr_scale", dest="s2_align_lr_scale", default=1.0, type="float")

    parser.add_option("--max_epoch_s3", dest="max_epoch_s3", default=200, type="int")
    parser.add_option("--s3_min_epoch", dest="s3_min_epoch", default=20, type="int")
    parser.add_option("--patience_s3", dest="patience_s3", default=60, type="int")
    parser.add_option("--s3_diag_weight", dest="s3_diag_weight", default=1.0, type="float")
    parser.add_option("--s3_binary_weight", dest="s3_binary_weight", default=0.1, type="float")
    parser.add_option("--s3_topk", dest="s3_topk", default=8, type="int")
    parser.add_option("--s3_abnormal_margin", dest="s3_abnormal_margin", default=0.0, type="float")
    parser.add_option("--s3_min_pos", dest="s3_min_pos", default=1, type="int")
    parser.add_option("--s3_max_pos_weight", dest="s3_max_pos_weight", default=40.0, type="float")
    parser.add_option("--s3_enforce_topk", dest="s3_enforce_topk", default=1, type="int")
    parser.add_option("--s3_dynamic_k", dest="s3_dynamic_k", default=1, type="int")
    parser.add_option("--s3_dynamic_min_k", dest="s3_dynamic_min_k", default=3, type="int")
    parser.add_option("--s3_dynamic_max_k", dest="s3_dynamic_max_k", default=8, type="int")
    parser.add_option("--s3_dynamic_z", dest="s3_dynamic_z", default=1.0, type="float")
    parser.add_option("--s3_severity_count_temp", dest="s3_severity_count_temp", default=1.0, type="float")
    parser.add_option("--s3_severity_rank_weight", dest="s3_severity_rank_weight", default=0.02, type="float")
    parser.add_option("--s3_severity_rank_temp", dest="s3_severity_rank_temp", default=1.0, type="float")
    parser.add_option("--s3_severity_rank_scale_floor", dest="s3_severity_rank_scale_floor", default=1.0, type="float")
    parser.add_option("--s3_severity_corr_weight", dest="s3_severity_corr_weight", default=0.0, type="float")
    parser.add_option("--s3_severity_corr_eps", dest="s3_severity_corr_eps", default=1e-6, type="float")
    parser.add_option("--s3_hc_sparsity_weight", dest="s3_hc_sparsity_weight", default=0.0, type="float")
    parser.add_option("--s3_hc_sparsity_budget", dest="s3_hc_sparsity_budget", default=5.0, type="float")
    parser.add_option("--s3_hc_sparsity_temp", dest="s3_hc_sparsity_temp", default=2.0, type="float")
    parser.add_option("--s3_node_lr_scale", dest="s3_node_lr_scale", default=0.1, type="float")
    parser.add_option("--s3_estimator_lr_scale", dest="s3_estimator_lr_scale", default=1.0, type="float")
    parser.add_option("--mapping_xlsx", dest="mapping_xlsx", default="./Nanjing-sheet(final).xlsx", type="str")
    parser.add_option("--mapping_sheet", dest="mapping_sheet", default="final", type="str")
    parser.add_option("--mapping_groups", dest="mapping_groups", default="auto", type="str")
    parser.add_option("--s3_use_severity", dest="s3_use_severity", default=1, type="int")
    parser.add_option("--s3_severity_csv", dest="s3_severity_csv", default="./result_patient_severity_v2/patient_severity_labels.csv", type="str")
    parser.add_option("--s3_unknown_sev_as", dest="s3_unknown_sev_as", default=1, type="int")
    parser.add_option("--s3_sev_k_mild", dest="s3_sev_k_mild", default=4, type="int")
    parser.add_option("--s3_sev_k_moderate", dest="s3_sev_k_moderate", default=7, type="int")
    parser.add_option("--s3_sev_k_severe", dest="s3_sev_k_severe", default=10, type="int")
    parser.add_option("--s3_report_severity_abnormal_stats", dest="s3_report_severity_abnormal_stats", default=1, type="int")
    parser.add_option("--s3_save_abnormal_region_csv", dest="s3_save_abnormal_region_csv", default=0, type="int")

    parser.add_option("--max_epoch_s4", dest="max_epoch_s4", default=100, type="int")
    parser.add_option("--s4_min_epoch", dest="s4_min_epoch", default=10, type="int")
    parser.add_option("--patience_s4", dest="patience_s4", default=33, type="int")
    parser.add_option("--s4_early_stop_metric", dest="s4_early_stop_metric", default="Acc", type="str")
    parser.add_option("--s4_node_lr_scale", dest="s4_node_lr_scale", default=1.0, type="float")
    parser.add_option("--s4_predict_abnormal_regions", dest="s4_predict_abnormal_regions", default=1, type="int")
    parser.add_option("--s4_report_stage3_abnormal_regions", dest="s4_report_stage3_abnormal_regions", default=1, type="int")
    parser.add_option("--s4_save_abnormal_region_csv", dest="s4_save_abnormal_region_csv", default=0, type="int")
    parser.add_option("--s4_severity_csv", dest="s4_severity_csv", default="./anonymized_private_data/severity_labels.csv", type="str")
    parser.add_option("--s4_unknown_sev_as", dest="s4_unknown_sev_as", default=1, type="int")
    return parser


def main():
    parser = build_parser()
    config, _ = parser.parse_args()
    normalize_dataset_config(config)
    os.environ["CUDA_VISIBLE_DEVICES"] = config.gpu

    config.base_unique_name = config.unique_name
    config.dataloader_worker_init_fn = default_worker_init_fn()
    logger, log_path = setup_logging(
        "stage1234_inmemory",
        config=config,
        log_dir=config.log_dir,
        log_file=config.log_file,
        level=config.log_level,
        capture_stdio=bool(int(config.log_capture_stdio)),
    )
    config.log_path = log_path
    log_run_info(logger, config)
    logger.info("In-memory pipeline enabled: checkpoints are kept as CPU state_dict objects and are not written to disk.")
    logger.info("Per-epoch logging and TensorBoard writing are disabled in this script.")

    with maybe_silent(bool(int(config.quiet_internal))):
        configure_reproducibility(config.seed, deterministic_strict=bool(int(config.deterministic_strict)))

    fold_start = int(max(0, config.fold_start))
    fold_end = min(5, fold_start + int(max(1, config.num_folds)))
    case_group = getattr(config, "case_group", "BD")

    skip_stage1 = bool(int(getattr(config, "skip_stage1", 0)))
    skip_stage2 = bool(int(getattr(config, "skip_stage2", 0)))
    skip_stage3 = bool(int(getattr(config, "skip_stage3", 0)))
    s2_placebo_diag = bool(int(getattr(config, "s2_placebo_diag", 0)))
    if skip_stage2 and s2_placebo_diag:
        raise ValueError("--skip_stage2 and --s2_placebo_diag are mutually exclusive: choose at most one.")

    stage1_desc = "Stage1(skipped)" if skip_stage1 else "Stage1"
    if skip_stage2:
        stage2_desc = "Stage2(skipped)"
    elif s2_placebo_diag:
        stage2_desc = "Stage2(placebo-diag)"
    else:
        stage2_desc = "Stage2"
    stage3_desc = "Stage3(skipped)" if skip_stage3 else "Stage3"
    pipeline_desc = f"{stage1_desc} -> {stage2_desc} -> {stage3_desc} -> Stage4"
    logger.info("Pipeline mode: %s", pipeline_desc)

    dump_stage4 = bool(int(getattr(config, "dump_stage4_ckpt", 0)))
    ckpt_dump_dir = getattr(config, "ckpt_dump_dir", "") or os.path.join(config.log_dir, "stage4_ckpt")
    if dump_stage4:
        os.makedirs(ckpt_dump_dir, exist_ok=True)
        logger.info("Stage4 checkpoint dump enabled -> %s", ckpt_dump_dir)

    stage1_results = []
    stage2_results = []
    stage3_results = []
    stage4_results = []
    all_stage3_abn_stats = []
    all_stage4_stage3_abn_stats = []
    all_stage4_abn_stats = []

    for fold in range(fold_start, fold_end):
        logger.info("")
        logger.info("===== Fold %d: %s =====", fold, pipeline_desc)
        if skip_stage1:
            stage1_state = init_state_for_fold_memory(config, fold, logger)
        else:
            stage1_state, stage1_metrics = run_stage1_for_fold_memory(config, fold, logger)
            stage1_results.append(stage1_metrics)

        # Dump the Stage1 backbone (for the per-stage representation probe, P2). Does not
        # affect training; just snapshots the shared node_encoder as it stands after Stage1.
        if dump_stage4 and not skip_stage1:
            s1_path = os.path.join(ckpt_dump_dir, f"{config.base_unique_name}_stage1_fold{fold}.pt")
            torch.save(stage1_state, s1_path)
            logger.info("[Fold%d][Stage1] dumped backbone state -> %s", fold, s1_path)

        # ---- Stage2, its placebo, or skip: produces the weights handed to Stage3 ----
        if skip_stage2:
            logger.info("[Fold%d][Stage2] skipped (--skip_stage2=1): Stage3 loads Stage1 weights.", fold)
            pre_stage3_state = stage1_state
        elif s2_placebo_diag:
            pre_stage3_state, _ = run_stage2_placebo_diag_for_fold_memory(config, fold, stage1_state, logger)
        else:
            pre_stage3_state, stage2_stats = run_stage2_for_fold_memory(config, fold, stage1_state, logger)
            stage2_results.append(stage2_stats)
            # Dump the Stage2 backbone (P2 per-stage representation probe). Training unaffected.
            if dump_stage4:
                s2_path = os.path.join(ckpt_dump_dir, f"{config.base_unique_name}_stage2_fold{fold}.pt")
                torch.save(pre_stage3_state, s2_path)
                logger.info("[Fold%d][Stage2] dumped backbone state -> %s", fold, s2_path)
        if pre_stage3_state is not stage1_state:
            del stage1_state

        # ---- Stage3 or skip: produces the weights handed to Stage4 ----
        if skip_stage3:
            logger.info("[Fold%d][Stage3] skipped (--skip_stage3=1): Stage4 loads pre-Stage3 weights.", fold)
            pre_stage4_state = pre_stage3_state
        else:
            pre_stage4_state, stage3_stats = run_stage3_for_fold_memory(config, fold, pre_stage3_state, logger)
            stage3_results.append(stage3_stats)
            if stage3_stats.get("severity_abnormal_region_stats"):
                all_stage3_abn_stats.append(stage3_stats["severity_abnormal_region_stats"])
        if pre_stage4_state is not pre_stage3_state:
            del pre_stage3_state

        stage4_state, stage4_metrics = run_stage4_for_fold_memory(config, fold, pre_stage4_state, logger)
        stage4_results.append(stage4_metrics)
        if dump_stage4:
            ckpt_path = os.path.join(ckpt_dump_dir, f"{config.base_unique_name}_stage4_fold{fold}.pt")
            torch.save(stage4_state, ckpt_path)
            logger.info("[Fold%d][Stage4] dumped final state_dict -> %s", fold, ckpt_path)
            # Also dump the Stage3 model + its auxiliary diagnosis head so the faithfulness
            # analysis can evaluate the self-consistent path (x -> Stage3 backbone -> estimator ->
            # abnormal_probs -> aux_head). The aux head is discarded downstream, so it must be
            # captured here from the Stage3 stats.
            if not skip_stage3:
                s3_path = os.path.join(ckpt_dump_dir, f"{config.base_unique_name}_stage3_fold{fold}.pt")
                torch.save(pre_stage4_state, s3_path)
                aux_state = stage3_stats.get("s3aux_state_dict")
                if aux_state is not None:
                    aux_path = os.path.join(ckpt_dump_dir, f"{config.base_unique_name}_s3aux_fold{fold}.pt")
                    torch.save(aux_state, aux_path)
                logger.info("[Fold%d][Stage3] dumped Stage3 state + aux head -> %s", fold, s3_path)
        if stage4_metrics.get("stage3_severity_abnormal_region_stats"):
            all_stage4_stage3_abn_stats.append(stage4_metrics["stage3_severity_abnormal_region_stats"])
        if stage4_metrics.get("stage4_severity_abnormal_region_stats"):
            all_stage4_abn_stats.append(stage4_metrics["stage4_severity_abnormal_region_stats"])
        del pre_stage4_state, stage4_state
        reset_cuda()

    log_numeric_summary(logger, "Stage1 Summary", stage1_results, METRIC_KEYS)
    log_numeric_summary(logger, "Stage2 Summary", stage2_results, STAGE2_STAT_KEYS)
    log_numeric_summary(logger, "Stage3 Summary", stage3_results, STAGE3_STAT_KEYS)
    log_numeric_summary(logger, "Stage4 Summary", stage4_results, METRIC_KEYS)

    if all_stage3_abn_stats:
        merged = merge_abnormal_region_count_stats(all_stage3_abn_stats)
        logger.info(
            "%s",
            format_abnormal_region_count_stats(
                f"\n=== Stage3 Test abnormal region count by {case_group} severity (all folds) ===",
                merged,
            ),
        )
    if all_stage4_stage3_abn_stats:
        merged = merge_abnormal_region_count_stats(all_stage4_stage3_abn_stats)
        logger.info(
            "%s",
            format_abnormal_region_count_stats(
                f"\n=== Stage4-loaded Stage3 abnormal region count by {case_group} severity (all folds) ===",
                merged,
            ),
        )
    if all_stage4_abn_stats:
        merged = merge_abnormal_region_count_stats(all_stage4_abn_stats)
        logger.info(
            "%s",
            format_abnormal_region_count_stats(
                f"\n=== Stage4 checkpoint test abnormal region count by {case_group} severity (all folds) ===",
                merged,
            ),
        )

    logger.info("Log file: %s", log_path)


if __name__ == "__main__":
    main()
