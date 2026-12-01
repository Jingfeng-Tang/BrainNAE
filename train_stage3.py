import os
import csv

import torch
from optparse import OptionParser
from torch import optim
from torch.utils.tensorboard import SummaryWriter

from analyze_scale_match_coverage import normalize_standard_id
from BNet_qwen import NLAE
from bd_dataset import BDDataset, normalize_dataset_config
from concept_dataset import aal116_en as concept_bd_dict
from logging_utils import log_run_info, setup_logging
from stage_train_qwen_common import (
    build_s3_region_targets,
    collect_abnormal_region_predictions_by_severity,
    compute_s3_cardinality_loss,
    compute_s3_severity_rank_loss,
    compute_s3_severity_correlation_loss,
    compute_s3_hc_soft_sparsity_loss,
    compute_s3_region_loss,
    configure_reproducibility,
    cosine_lr_scheduler_with_warmup,
    default_worker_init_fn,
    ensure_dir,
    format_abnormal_region_count_stats,
    make_loader,
    make_torch_generator,
    merge_abnormal_region_count_stats,
    safe_load_state_dict,
    validate_stage3,
)


def resolve_stage2_ckpt(config, fold_num):
    if config.init_ckpt:
        path = config.init_ckpt
        return path.replace("_fold0", f"_fold{fold_num}") if "_fold0" in path else path
    prev_name = f"{config.prev_unique_name}_fold{fold_num}"
    cp_dir = os.path.join(config.cp_path, config.dataset, prev_name)
    return os.path.join(cp_dir, "best_state2.pth")


def _parse_severity_id(row):
    raw_id = str(row.get("final_severity_id", "")).strip()
    if raw_id != "":
        try:
            sid = int(float(raw_id))
            if sid in (0, 1, 2):
                return sid
        except Exception:
            pass
    raw_name = str(row.get("final_severity", "")).strip().lower()
    if raw_name == "mild":
        return 0
    if raw_name == "moderate":
        return 1
    if raw_name == "severe":
        return 2
    return None


def load_severity_map_from_csv(csv_path):
    
    
    
    
    if not os.path.isfile(csv_path):
        raise FileNotFoundError(f"severity csv not found: {csv_path}")
    mapping = {}
    duplicate_conflict = 0
    with open(csv_path, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            sid = normalize_standard_id(row.get("mapping_standard_id", ""))
            if not sid:
                continue
            sev_id = _parse_severity_id(row)
            if sev_id is None:
                continue
            if sid in mapping and mapping[sid] != sev_id:
                duplicate_conflict += 1
                mapping[sid] = max(mapping[sid], sev_id)
            else:
                mapping[sid] = sev_id
    if not mapping:
        raise ValueError(f"No valid severity rows parsed from: {csv_path}")
    return mapping, {"duplicate_conflict": int(duplicate_conflict), "size": int(len(mapping))}


def attach_severity_to_datasets(trainset, valset, testset, config):
    
    
    case_group = getattr(config, "case_group", "BD")
    native_severity = getattr(trainset, "native_severity_id_by_real_idx", None)
    if native_severity is not None:
        unknown_as = int(config.s3_unknown_sev_as)
        if unknown_as not in (0, 1, 2):
            raise ValueError(f"s3_unknown_sev_as must be one of 0/1/2, got: {unknown_as}")

        total_size = int(trainset.labelList.shape[0])
        severity_id_by_real_idx = native_severity.clone().long()
        if severity_id_by_real_idx.numel() != total_size:
            raise RuntimeError(
                f"native severity size mismatch: {severity_id_by_real_idx.numel()} vs label size {total_size}"
            )

        native_known = getattr(trainset, "native_severity_known_by_real_idx", None)
        if native_known is None:
            severity_known_by_real_idx = (severity_id_by_real_idx >= 0) & (severity_id_by_real_idx <= 2)
        else:
            severity_known_by_real_idx = native_known.clone().bool()
            if severity_known_by_real_idx.numel() != total_size:
                raise RuntimeError(
                    f"native severity known size mismatch: {severity_known_by_real_idx.numel()} vs label size {total_size}"
                )

        labels_tensor = torch.tensor(trainset.labelList, dtype=torch.long)
        case_mask = labels_tensor == 1
        fallback_mask = case_mask & ~((severity_id_by_real_idx >= 0) & (severity_id_by_real_idx <= 2))
        severity_id_by_real_idx[fallback_mask] = unknown_as

        bd_total = int(case_mask.sum().item())
        bd_matched = int((case_mask & severity_known_by_real_idx).sum().item())
        bd_unknown = int((case_mask & ~severity_known_by_real_idx).sum().item())
        sev_hist = {
            sid: int((case_mask & (severity_id_by_real_idx == sid)).sum().item())
            for sid in (0, 1, 2)
        }

        for ds in (trainset, valset, testset):
            ds.severity_id_by_real_idx = severity_id_by_real_idx
            ds.severity_known_by_real_idx = severity_known_by_real_idx

        def _split_hist(ds):
            idx = torch.tensor(ds.index_list, dtype=torch.long)
            y = torch.tensor(ds.labelList[ds.index_list], dtype=torch.long)
            bd_idx = idx[y == 1]
            if bd_idx.numel() == 0:
                return {0: 0, 1: 0, 2: 0}
            sev = severity_id_by_real_idx[bd_idx]
            return {
                0: int((sev == 0).sum().item()),
                1: int((sev == 1).sum().item()),
                2: int((sev == 2).sum().item()),
            }

        source_path = getattr(trainset, "dataset_metadata", {}).get("source_path", "dataset-native")
        print(
            f"[Stage3][Severity] native severity from {source_path} | "
            f"{case_group} total={bd_total} | matched={bd_matched} | "
            f"unknown_fallback={bd_unknown} | hist(m/m/s)={sev_hist[0]}/{sev_hist[1]}/{sev_hist[2]}"
        )
        tr = _split_hist(trainset)
        va = _split_hist(valset)
        te = _split_hist(testset)
        print(f"[Stage3][Severity][train] mild/moderate/severe={tr[0]}/{tr[1]}/{tr[2]}")
        print(f"[Stage3][Severity][val] mild/moderate/severe={va[0]}/{va[1]}/{va[2]}")
        print(f"[Stage3][Severity][test] mild/moderate/severe={te[0]}/{te[1]}/{te[2]}")
        return

    csv_path = os.path.abspath(config.s3_severity_csv)
    sev_map, sev_info = load_severity_map_from_csv(csv_path)
    
    
    
    unknown_as = int(config.s3_unknown_sev_as)
    if unknown_as not in (0, 1, 2):
        raise ValueError(f"s3_unknown_sev_as must be one of 0/1/2, got: {unknown_as}")

    if not hasattr(trainset, "standard_ids") or trainset.standard_ids is None:
        raise RuntimeError(
            "Dataset standard_ids are required for severity-aware Stage3. "
            "Please ensure use_dataset_standard_ids=1."
        )

    total_size = int(trainset.labelList.shape[0])
    if len(trainset.standard_ids) != total_size:
        raise RuntimeError(
            f"standard_ids size mismatch: {len(trainset.standard_ids)} vs label size {total_size}"
        )

    severity_id_by_real_idx = torch.full((total_size,), -1, dtype=torch.long)
    severity_known_by_real_idx = torch.zeros((total_size,), dtype=torch.bool)
    bd_total = 0
    bd_matched = 0
    bd_unknown = 0
    sev_hist = {0: 0, 1: 0, 2: 0}
    for i in range(total_size):
        label_i = int(trainset.labelList[i])
        if label_i != 1:
            continue
        
        
        bd_total += 1
        sid = normalize_standard_id(trainset.standard_ids[i])
        if sid in sev_map:
            
            sev_id = int(sev_map[sid])
            bd_matched += 1
            severity_known_by_real_idx[i] = True
        else:
            
            
            
            sev_id = unknown_as
            bd_unknown += 1
        severity_id_by_real_idx[i] = sev_id
        sev_hist[sev_id] += 1

    match_ratio = float(bd_matched / max(bd_total, 1))
    if match_ratio < 0.5:
        print(
            f"[Stage3][Severity][WARN] low {case_group} severity match ratio: {match_ratio:.2%}. "
            "Please check mapping_groups / mapping_sheet / severity csv."
        )

    for ds in (trainset, valset, testset):
        ds.severity_id_by_real_idx = severity_id_by_real_idx
        ds.severity_known_by_real_idx = severity_known_by_real_idx

    def _split_hist(ds):
        idx = torch.tensor(ds.index_list, dtype=torch.long)
        y = torch.tensor(ds.labelList[ds.index_list], dtype=torch.long)
        bd_idx = idx[y == 1]
        if bd_idx.numel() == 0:
            return {0: 0, 1: 0, 2: 0}
        sev = severity_id_by_real_idx[bd_idx]
        return {
            0: int((sev == 0).sum().item()),
            1: int((sev == 1).sum().item()),
            2: int((sev == 2).sum().item()),
        }

    print(
        f"[Stage3][Severity] csv={csv_path} | map_size={sev_info['size']} | "
        f"dup_conflict={sev_info['duplicate_conflict']}"
    )
    print(
        f"[Stage3][Severity] {case_group} total={bd_total} | matched={bd_matched} | "
        f"unknown_fallback={bd_unknown} | hist(m/m/s)={sev_hist[0]}/{sev_hist[1]}/{sev_hist[2]}"
    )
    tr = _split_hist(trainset)
    va = _split_hist(valset)
    te = _split_hist(testset)
    print(f"[Stage3][Severity][train] mild/moderate/severe={tr[0]}/{tr[1]}/{tr[2]}")
    print(f"[Stage3][Severity][val] mild/moderate/severe={va[0]}/{va[1]}/{va[2]}")
    print(f"[Stage3][Severity][test] mild/moderate/severe={te[0]}/{te[1]}/{te[2]}")


def run_stage3_for_fold(config, fold_num):
    device = "cuda"
    case_group = getattr(config, "case_group", "BD")
    fold_seed = int(config.seed) + int(fold_num)
    configure_reproducibility(fold_seed, deterministic_strict=bool(int(config.deterministic_strict)))

    config.flag = fold_num
    config.num_class = 2
    config.unique_name = f"{config.base_unique_name}_fold{fold_num}"
    is_severity_aware = bool(int(getattr(config, "s3_use_severity", 0)))
    if is_severity_aware:
        # Enable sample identity returns + standard_id lookup in dataset.
        config.return_index = 1
        config.use_dataset_standard_ids = 1

    trainset = BDDataset(config.data_path, mode="train", flag=fold_num, config=config)
    valset = BDDataset(config.data_path, mode="val", flag=fold_num, config=config)
    testset = BDDataset(config.data_path, mode="test", flag=fold_num, config=config)
    if is_severity_aware:
        attach_severity_to_datasets(trainset, valset, testset, config)

    train_loader = make_loader(
        trainset, config.batch_size, True, config.num_workers_train, True,
        worker_init_fn=config.dataloader_worker_init_fn,
        generator=make_torch_generator(fold_seed + 33),
        pin_memory=bool(config.pin_memory), persistent_workers=bool(config.persistent_workers),
        prefetch_factor=config.prefetch_factor
    )
    val_loader = make_loader(
        valset, config.batch_size, False, config.num_workers_eval, False,
        worker_init_fn=config.dataloader_worker_init_fn,
        pin_memory=bool(config.pin_memory), persistent_workers=bool(config.persistent_workers),
        prefetch_factor=config.prefetch_factor
    )
    test_loader = make_loader(
        testset, config.batch_size, False, config.num_workers_eval, False,
        worker_init_fn=config.dataloader_worker_init_fn,
        pin_memory=bool(config.pin_memory), persistent_workers=bool(config.persistent_workers),
        prefetch_factor=config.prefetch_factor
    )

    example_tensor = torch.randn(1, 1, 116, 116)
    model = NLAE(
        concept_list=concept_bd_dict,
        example_tensor=example_tensor,
        config=config,
        embedding_path=config.emb_path
    ).to(device)

    stage2_ckpt = resolve_stage2_ckpt(config, fold_num)
    if not os.path.isfile(stage2_ckpt):
        raise FileNotFoundError(f"Stage3 needs Stage2 checkpoint, not found: {stage2_ckpt}")
    model.load_state_dict(safe_load_state_dict(stage2_ckpt, device=device))
    print(f"[Stage3][Fold{fold_num}] loaded Stage2 checkpoint: {stage2_ckpt}")

    optimizer = optim.AdamW([
        {"params": model.get_node_encoder_params(), "lr": config.lr * float(config.s3_node_lr_scale)},
        {"params": model.get_estimator_params(), "lr": config.lr * float(config.s3_estimator_lr_scale)},
    ], weight_decay=0.01)

    cp_dir = os.path.join(config.cp_path, config.dataset, config.unique_name)
    ensure_dir(cp_dir)
    best_ckpt = os.path.join(cp_dir, "best_state3.pth")
    writer = SummaryWriter(cp_dir)

    best_bd_nonempty = float("-inf")
    best_gap = float("-inf")
    best_severity_monotonic = float("-inf")
    best_severity_mono_score = float("-inf")
    best_val_loss = float("inf")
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
    saved_any = False
    patience_counter = 0
    min_epoch_s3 = int(config.s3_min_epoch)
    patience_s3 = int(config.patience_s3)
    max_epoch_s3 = int(config.max_epoch_s3)
    is_dynamic_k = bool(int(getattr(config, "s3_dynamic_k", 1)))
    severity_to_k = None
    severity_to_target = None
    if is_severity_aware:
        
        
        
        pseudo_label_mode = "severity"
        severity_to_k = {
            0: int(config.s3_sev_k_mild),
            1: int(config.s3_sev_k_moderate),
            2: int(config.s3_sev_k_severe),
        }
        severity_to_target = {
            0: float(config.s3_sev_target_mild),
            1: float(config.s3_sev_target_moderate),
            2: float(config.s3_sev_target_severe),
        }
        print(
            f"[Stage3][Fold{fold_num}] PseudoLabel(severity) | "
            f"k(m/mod/s)={severity_to_k[0]}/{severity_to_k[1]}/{severity_to_k[2]} | "
            f"target(m/mod/s)={severity_to_target[0]:.1f}/{severity_to_target[1]:.1f}/{severity_to_target[2]:.1f}"
        )
    elif is_dynamic_k:
        
        
        pseudo_label_mode = "dynamic"
        print(
            f"[Stage3][Fold{fold_num}] PseudoLabel(dynamic) | "
            f"k_range=[{int(getattr(config, 's3_dynamic_min_k', 3))}, {int(getattr(config, 's3_dynamic_max_k', 8))}] | "
            f"z={float(getattr(config, 's3_dynamic_z', 1.0)):.2f}"
        )
    else:
        
        
        pseudo_label_mode = "fixed"
        print(
            f"[Stage3][Fold{fold_num}] PseudoLabel(fixed) | "
            f"topk={int(config.s3_topk)} | enforce_topk={int(config.s3_enforce_topk)}"
        )

    severity_map_device = (
        trainset.severity_id_by_real_idx.to(device=device, dtype=torch.long)
        if is_severity_aware else None
    )
    severity_known_map_device = (
        trainset.severity_known_by_real_idx.to(device=device, dtype=torch.bool)
        if is_severity_aware and hasattr(trainset, "severity_known_by_real_idx") else None
    )
    for epoch in range(max_epoch_s3):
        model.train()
        current_lrs = cosine_lr_scheduler_with_warmup(
            optimizer, epoch=epoch, warmup_epoch=int(config.warmup_epoch),
            max_epoch=max_epoch_s3, min_lr_ratio=float(config.lr_min_ratio)
        )
        node_lr = float(current_lrs[0]) if len(current_lrs) > 0 else float(config.lr)
        estimator_lr = float(current_lrs[1]) if len(current_lrs) > 1 else node_lr

        train_loss_sum = 0.0
        train_hc_sparse_loss_sum = 0.0
        train_num_samples = 0
        train_count = 0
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
            image_logits, estimator_logits = model(x, state=3)
            bd_severity_ids = None
            bd_severity_known = None
            if is_severity_aware:
                sample_severity = severity_map_device[real_idx]
                bd_severity_ids = sample_severity[y == 1]
                if severity_known_map_device is not None:
                    sample_severity_known = severity_known_map_device[real_idx]
                    bd_severity_known = sample_severity_known[y == 1]

            
            
            region_targets, bd_target_counts = build_s3_region_targets(
                image_logits=image_logits.detach(),
                diagnosis_labels=y,
                topk=int(config.s3_topk),
                abnormal_margin=float(config.s3_abnormal_margin),
                min_pos=int(config.s3_min_pos),
                enforce_topk=bool(int(config.s3_enforce_topk)),
                dynamic_k=is_dynamic_k,
                dynamic_min_k=int(getattr(config, "s3_dynamic_min_k", 3)),
                dynamic_max_k=int(getattr(config, "s3_dynamic_max_k", 8)),
                dynamic_z=float(getattr(config, "s3_dynamic_z", 1.0)),
                bd_severity_ids=bd_severity_ids if is_severity_aware else None,
                severity_to_k=severity_to_k if is_severity_aware else None,
                return_bd_target_counts=True,
            )
            
            loss_cp, _ = compute_s3_region_loss(
                estimator_logits=estimator_logits,
                region_targets=region_targets,
                max_pos_weight=float(config.s3_max_pos_weight)
            )
            
            
            loss_card = compute_s3_cardinality_loss(
                estimator_logits=estimator_logits,
                diagnosis_labels=y,
                target_bd_count=float(config.s3_target_bd_count),
                max_hc_count=float(config.s3_max_hc_count),
                bd_target_counts=bd_target_counts if is_dynamic_k else None,
                count_temp=float(config.s3_count_temp),
                bd_severity_ids=bd_severity_ids if is_severity_aware else None,
                severity_to_target_count=severity_to_target if is_severity_aware else None,
                hc_weight=float(config.s3_cardinality_hc_weight),
                bd_weight=float(config.s3_cardinality_bd_weight),
            )
            loss_hc_sparse = compute_s3_hc_soft_sparsity_loss(
                estimator_logits=estimator_logits,
                diagnosis_labels=y,
                budget=float(config.s3_hc_sparsity_budget),
                temp=float(config.s3_hc_sparsity_temp),
            )
            loss_rank = compute_s3_severity_rank_loss(
                estimator_logits=estimator_logits,
                diagnosis_labels=y,
                bd_severity_ids=bd_severity_ids if is_severity_aware else None,
                bd_severity_known=bd_severity_known if is_severity_aware else None,
                count_temp=float(config.s3_severity_count_temp),
                rank_temp=float(config.s3_severity_rank_temp),
                scale_floor=float(config.s3_severity_rank_scale_floor),
            )
            loss_corr = compute_s3_severity_correlation_loss(
                estimator_logits=estimator_logits,
                diagnosis_labels=y,
                bd_severity_ids=bd_severity_ids if is_severity_aware else None,
                bd_severity_known=bd_severity_known if is_severity_aware else None,
                count_temp=float(config.s3_severity_count_temp),
                eps=float(config.s3_severity_corr_eps),
            )
            
            loss = loss_cp + float(config.s3_cardinality_weight) * loss_card
            loss = loss + float(config.s3_severity_rank_weight) * loss_rank
            loss = loss + float(config.s3_severity_corr_weight) * loss_corr
            loss = loss + float(config.s3_hc_sparsity_weight) * loss_hc_sparse
            loss.backward()
            optimizer.step()
            bsz = int(y.size(0))
            train_loss_sum += float(loss.item()) * bsz
            train_hc_sparse_loss_sum += float(loss_hc_sparse.item()) * bsz
            train_num_samples += bsz
            train_count += 1

        avg_train_loss = train_loss_sum / max(train_num_samples, 1)
        avg_train_hc_sparse_loss = train_hc_sparse_loss_sum / max(train_num_samples, 1)
        val_loss, val_stats = validate_stage3(
            model, val_loader,
            s3_topk=int(config.s3_topk),
            s3_abnormal_margin=float(config.s3_abnormal_margin),
            s3_min_pos=int(config.s3_min_pos),
            s3_max_pos_weight=float(config.s3_max_pos_weight),
            s3_enforce_topk=bool(int(config.s3_enforce_topk)),
            s3_cardinality_weight=float(config.s3_cardinality_weight),
            s3_target_bd_count=float(config.s3_target_bd_count),
            s3_max_hc_count=float(config.s3_max_hc_count),
            s3_count_temp=float(config.s3_count_temp),
            s3_cardinality_hc_weight=float(config.s3_cardinality_hc_weight),
            s3_cardinality_bd_weight=float(config.s3_cardinality_bd_weight),
            s3_severity_count_temp=float(config.s3_severity_count_temp),
            s3_severity_rank_weight=float(config.s3_severity_rank_weight),
            s3_severity_rank_temp=float(config.s3_severity_rank_temp),
            s3_severity_rank_scale_floor=float(config.s3_severity_rank_scale_floor),
            s3_severity_corr_weight=float(config.s3_severity_corr_weight),
            s3_severity_corr_eps=float(config.s3_severity_corr_eps),
            s3_hc_sparsity_weight=float(config.s3_hc_sparsity_weight),
            s3_hc_sparsity_budget=float(config.s3_hc_sparsity_budget),
            s3_hc_sparsity_temp=float(config.s3_hc_sparsity_temp),
            s3_dynamic_k=is_dynamic_k,
            s3_dynamic_min_k=int(getattr(config, "s3_dynamic_min_k", 3)),
            s3_dynamic_max_k=int(getattr(config, "s3_dynamic_max_k", 8)),
            s3_dynamic_z=float(getattr(config, "s3_dynamic_z", 1.0)),
            s3_severity_aware=is_severity_aware,
            s3_sev2k=severity_to_k,
            s3_sev2target=severity_to_target,
            device=device
        )
        writer.add_scalar("Stage3/TrainLoss", avg_train_loss, epoch + 1)
        writer.add_scalar("Stage3/ValLoss", val_loss, epoch + 1)
        writer.add_scalar("Stage3/ValGap", val_stats["gap"], epoch + 1)
        writer.add_scalar("Stage3/ValBDNonEmpty", val_stats.get("bd_nonempty_rate", 0.0), epoch + 1)
        writer.add_scalar("Stage3/ValHCNonEmpty", val_stats.get("hc_nonempty_rate", 0.0), epoch + 1)
        writer.add_scalar("Stage3/ValSeverityMonotonic", val_stats.get("severity_monotonic", 0.0), epoch + 1)
        writer.add_scalar("Stage3/ValSeverityMonoScore", val_stats.get("severity_mono_score", 0.0), epoch + 1)
        writer.add_scalar("Stage3/ValSeverityMildAbn", val_stats.get("sev_mild_abn", 0.0), epoch + 1)
        writer.add_scalar("Stage3/ValSeverityModerateAbn", val_stats.get("sev_moderate_abn", 0.0), epoch + 1)
        writer.add_scalar("Stage3/ValSeveritySevereAbn", val_stats.get("sev_severe_abn", 0.0), epoch + 1)
        if float(config.s3_hc_sparsity_weight) != 0.0:
            writer.add_scalar("Stage3/TrainHCSparsityLoss", avg_train_hc_sparse_loss, epoch + 1)
        writer.add_scalar("Stage3/LR_NodeEncoder", node_lr, epoch + 1)
        writer.add_scalar("Stage3/LR_Estimator", estimator_lr, epoch + 1)

        gap = val_stats["gap"]
        bd_nonempty = float(val_stats.get("bd_nonempty_rate", 0.0))
        severity_monotonic = float(val_stats.get("severity_monotonic", 0.0))
        severity_mono_score = float(val_stats.get("severity_mono_score", 0.0))
        early_stop_active = (epoch + 1) >= min_epoch_s3
        epoch_status = "warmup" if not early_stop_active else "no_improve"
        better_nonempty = (bd_nonempty > best_bd_nonempty + 1e-6)
        tie_nonempty = (abs(bd_nonempty - best_bd_nonempty) <= 1e-6)
        better_gap = tie_nonempty and (gap > best_gap + 1e-6)
        tie_gap = tie_nonempty and (abs(gap - best_gap) <= 1e-6)
        better_mono = tie_gap and (severity_monotonic > best_severity_monotonic + 1e-6)
        tie_mono = tie_gap and (abs(severity_monotonic - best_severity_monotonic) <= 1e-6)
        better_mono_score = tie_mono and (severity_mono_score > best_severity_mono_score + 1e-6)
        tie_mono_score = tie_mono and (abs(severity_mono_score - best_severity_mono_score) <= 1e-6)
        better_loss = tie_mono_score and (val_loss < best_val_loss)
        is_new_best = better_nonempty or better_gap or better_mono or better_mono_score or better_loss

        if early_stop_active and is_new_best:
            best_bd_nonempty = bd_nonempty
            best_gap = gap
            best_severity_monotonic = severity_monotonic
            best_severity_mono_score = severity_mono_score
            best_val_loss = val_loss
            torch.save(model.state_dict(), best_ckpt)
            saved_any = True
            _, test_stats = validate_stage3(
                model, test_loader,
                s3_topk=int(config.s3_topk),
                s3_abnormal_margin=float(config.s3_abnormal_margin),
                s3_min_pos=int(config.s3_min_pos),
                s3_max_pos_weight=float(config.s3_max_pos_weight),
                s3_enforce_topk=bool(int(config.s3_enforce_topk)),
                s3_cardinality_weight=float(config.s3_cardinality_weight),
                s3_target_bd_count=float(config.s3_target_bd_count),
                s3_max_hc_count=float(config.s3_max_hc_count),
                s3_count_temp=float(config.s3_count_temp),
                s3_cardinality_hc_weight=float(config.s3_cardinality_hc_weight),
                s3_cardinality_bd_weight=float(config.s3_cardinality_bd_weight),
                s3_severity_count_temp=float(config.s3_severity_count_temp),
                s3_severity_rank_weight=float(config.s3_severity_rank_weight),
                s3_severity_rank_temp=float(config.s3_severity_rank_temp),
                s3_severity_rank_scale_floor=float(config.s3_severity_rank_scale_floor),
                s3_severity_corr_weight=float(config.s3_severity_corr_weight),
                s3_severity_corr_eps=float(config.s3_severity_corr_eps),
                s3_hc_sparsity_weight=float(config.s3_hc_sparsity_weight),
                s3_hc_sparsity_budget=float(config.s3_hc_sparsity_budget),
                s3_hc_sparsity_temp=float(config.s3_hc_sparsity_temp),
                s3_dynamic_k=is_dynamic_k,
                s3_dynamic_min_k=int(getattr(config, "s3_dynamic_min_k", 3)),
                s3_dynamic_max_k=int(getattr(config, "s3_dynamic_max_k", 8)),
                s3_dynamic_z=float(getattr(config, "s3_dynamic_z", 1.0)),
                s3_severity_aware=is_severity_aware,
                s3_sev2k=severity_to_k,
                s3_sev2target=severity_to_target,
                device=device
            )
            best_test_stats = test_stats
            patience_counter = 0
            epoch_status = "new_best"
            print(
                f"  >>> new best | Val{case_group}NonEmpty {bd_nonempty:.2%} | ValGap {gap:.2f} | "
                f"ValSeverityMono {severity_monotonic:.0f} | ValSeverityScore {severity_mono_score:.3f} | "
                f"Test{case_group}NonEmpty {test_stats.get('bd_nonempty_rate', 0.0):.2%} | TestGap {test_stats['gap']:.2f}"
            )
        else:
            if early_stop_active:
                patience_counter += 1
            else:
                patience_counter = 0

        patience_left = max(patience_s3 - patience_counter, 0) if early_stop_active else patience_s3
        writer.add_scalar("Stage3/EarlyStopPatienceCounter", float(patience_counter), epoch + 1)
        hc_sparse_msg = (
            f"HCSparse {avg_train_hc_sparse_loss:.4f} | "
            if float(config.s3_hc_sparsity_weight) != 0.0
            else ""
        )
        print(
            f"[Stage3][Fold{fold_num}] Epoch {epoch + 1}/{max_epoch_s3} | "
            f"TrainLoss {avg_train_loss:.4f} | ValLoss {val_loss:.4f} | "
            f"{hc_sparse_msg}"
            f"ValAbnHC {val_stats['abn_hc']:.2f} | ValAbn{case_group} {val_stats['abn_bd']:.2f} | "
            f"Gap {val_stats['gap']:.2f} | {case_group}NonEmpty {val_stats.get('bd_nonempty_rate', 0.0):.2%} | "
            f"SevAbn {val_stats.get('sev_mild_abn', 0.0):.2f}/"
            f"{val_stats.get('sev_moderate_abn', 0.0):.2f}/"
            f"{val_stats.get('sev_severe_abn', 0.0):.2f} | "
            f"SevMono {val_stats.get('severity_monotonic', 0.0):.0f} | "
            f"PseudoLabel({pseudo_label_mode}) | "
            f"ES {'ON' if early_stop_active else f'OFF(<{min_epoch_s3})'} | "
            f"Patience {patience_counter}/{patience_s3} (left {patience_left}) | "
            f"Status {epoch_status}"
        )

        early_stop_triggered = early_stop_active and (patience_counter >= patience_s3)
        max_epoch_triggered = (epoch + 1) >= max_epoch_s3
        if early_stop_triggered or max_epoch_triggered:
            stop_reason = "early_stop_patience" if early_stop_triggered else "reach_max_epoch"
            print(
                f"[Stage3][Fold{fold_num}] stop at epoch {epoch + 1}/{max_epoch_s3} | "
                f"reason={stop_reason} | best {case_group}NonEmpty {best_bd_nonempty:.2%} | "
                f"best gap {best_gap:.2f} | best SevMono {best_severity_monotonic:.0f} | "
                f"best SevScore {best_severity_mono_score:.3f}"
            )
            break

    severity_abn_stats = None
    severity_abn_csv = ""
    report_severity_abn = bool(int(getattr(config, "s3_report_severity_abnormal_stats", 1)))
    if report_severity_abn:
        if is_severity_aware:
            if saved_any and os.path.isfile(best_ckpt):
                model.load_state_dict(safe_load_state_dict(best_ckpt, device=device))
                print(f"[Stage3][Fold{fold_num}] loaded best checkpoint for severity abnormal report: {best_ckpt}")
            else:
                print(
                    f"[Stage3][Fold{fold_num}][WARN] no saved best checkpoint in this run; "
                    "using current model for severity abnormal report."
                )
            if bool(int(getattr(config, "s3_save_abnormal_region_csv", 1))):
                severity_abn_csv = os.path.join(cp_dir, "test_abnormal_regions_by_severity_stage3.csv")
            severity_abn_stats = collect_abnormal_region_predictions_by_severity(
                model=model,
                dataloader=test_loader,
                device=device,
                severity_id_by_real_idx=testset.severity_id_by_real_idx,
                severity_known_by_real_idx=getattr(testset, "severity_known_by_real_idx", None),
                output_csv_path=severity_abn_csv if severity_abn_csv else None,
                concept_keys=getattr(model, "concept_keys", None),
            )
            print(format_abnormal_region_count_stats(
                f"[Stage3][Fold{fold_num}] Test abnormal region count by {case_group} severity",
                severity_abn_stats,
            ))
            if severity_abn_csv:
                print(f"[Stage3][Fold{fold_num}] abnormal region prediction csv: {severity_abn_csv}")
        else:
            print(
                f"[Stage3][Fold{fold_num}] severity abnormal report skipped: "
                "s3_use_severity=0, no severity labels are attached."
            )

    writer.close()
    del model
    torch.cuda.empty_cache()
    best_test_stats["severity_abnormal_region_stats"] = severity_abn_stats
    best_test_stats["severity_abnormal_region_csv"] = severity_abn_csv
    return best_test_stats


if __name__ == "__main__":
    parser = OptionParser()
    parser.add_option("--gpu", dest="gpu", default="6", type="str")
    parser.add_option("--seed", dest="seed", default=29, type="int")
    parser.add_option("--deterministic_strict", dest="deterministic_strict", default=1, type="int")
    parser.add_option("--dataset", dest="dataset", default="bddataset", type="str")
    parser.add_option("--diagnosis_task", dest="diagnosis_task", default="auto", type="str")
    parser.add_option("--dataset_prefix", dest="dataset_prefix", default="", type="str")
    parser.add_option("--data-path", dest="data_path", default="/path/to/private_dataset/", type="str")
    parser.add_option("--cp_path", dest="cp_path", default="./checkpoint/", type="str")
    parser.add_option("--unique_name", dest="unique_name", default="NLAE_Stage3", type="str")
    parser.add_option("--prev_unique_name", dest="prev_unique_name", default="NLAE_Stage2", type="str")
    parser.add_option("--emb_path", dest="emb_path", default="./qwen3_brain_embeddings.pt", type="str")
    parser.add_option("--init_ckpt", dest="init_ckpt", default="", type="str")
    parser.add_option("--batch_size", dest="batch_size", default=16, type="int")
    parser.add_option("--lr", dest="lr", default=0.0001, type="float")
    parser.add_option("--warmup_epoch", dest="warmup_epoch", default=5, type="int")
    parser.add_option("--max_epoch_s3", dest="max_epoch_s3", default=200, type="int")
    parser.add_option("--s3_min_epoch", dest="s3_min_epoch", default=20, type="int")
    parser.add_option("--patience_s3", dest="patience_s3", default=60, type="int")
    parser.add_option("--lr_min_ratio", dest="lr_min_ratio", default=0.1, type="float")
    parser.add_option("--max_grad_norm", dest="max_grad_norm", default=3.0, type="float")
    parser.add_option("--s3_topk", dest="s3_topk", default=8, type="int")
    parser.add_option("--s3_abnormal_margin", dest="s3_abnormal_margin", default=0.0, type="float")
    parser.add_option("--s3_min_pos", dest="s3_min_pos", default=1, type="int")
    parser.add_option("--s3_max_pos_weight", dest="s3_max_pos_weight", default=40.0, type="float")
    parser.add_option("--s3_enforce_topk", dest="s3_enforce_topk", default=1, type="int")
    parser.add_option("--s3_dynamic_k", dest="s3_dynamic_k", default=1, type="int")
    parser.add_option("--s3_dynamic_min_k", dest="s3_dynamic_min_k", default=3, type="int")
    parser.add_option("--s3_dynamic_max_k", dest="s3_dynamic_max_k", default=8, type="int")
    parser.add_option("--s3_dynamic_z", dest="s3_dynamic_z", default=1.0, type="float")
    parser.add_option("--s3_cardinality_weight", dest="s3_cardinality_weight", default=0.1, type="float") #33
    parser.add_option("--s3_cardinality_hc_weight", dest="s3_cardinality_hc_weight", default=1.0, type="float")
    parser.add_option("--s3_cardinality_bd_weight", dest="s3_cardinality_bd_weight", default=1.0, type="float")
    parser.add_option("--s3_severity_count_temp", dest="s3_severity_count_temp", default=1.0, type="float")
    parser.add_option("--s3_severity_rank_weight", dest="s3_severity_rank_weight", default=0.0, type="float")
    parser.add_option("--s3_severity_rank_temp", dest="s3_severity_rank_temp", default=1.0, type="float")
    parser.add_option("--s3_severity_rank_scale_floor", dest="s3_severity_rank_scale_floor", default=1.0, type="float")
    parser.add_option("--s3_severity_corr_weight", dest="s3_severity_corr_weight", default=0.0, type="float")
    parser.add_option("--s3_severity_corr_eps", dest="s3_severity_corr_eps", default=1e-6, type="float")
    parser.add_option("--s3_hc_sparsity_weight", dest="s3_hc_sparsity_weight", default=0.0, type="float")
    parser.add_option("--s3_hc_sparsity_budget", dest="s3_hc_sparsity_budget", default=5.0, type="float")
    parser.add_option("--s3_hc_sparsity_temp", dest="s3_hc_sparsity_temp", default=2.0, type="float")
    parser.add_option("--s3_target_bd_count", dest="s3_target_bd_count", default=8.0, type="float")
    parser.add_option("--s3_max_hc_count", dest="s3_max_hc_count", default=0.5, type="float")
    parser.add_option("--s3_count_temp", dest="s3_count_temp", default=0.10, type="float")
    parser.add_option("--s3_node_lr_scale", dest="s3_node_lr_scale", default=0.1, type="float") #33
    parser.add_option("--s3_estimator_lr_scale", dest="s3_estimator_lr_scale", default=1.00, type="float")
    parser.add_option("--num_workers_train", dest="num_workers_train", default=4, type="int")
    parser.add_option("--num_workers_eval", dest="num_workers_eval", default=2, type="int")
    parser.add_option("--pin_memory", dest="pin_memory", default=1, type="int")
    parser.add_option("--persistent_workers", dest="persistent_workers", default=1, type="int")
    parser.add_option("--prefetch_factor", dest="prefetch_factor", default=2, type="int")
    parser.add_option("--num_folds", dest="num_folds", default=5, type="int")
    parser.add_option("--fold_start", dest="fold_start", default=0, type="int")
    parser.add_option("--mapping_xlsx", dest="mapping_xlsx", default="./Nanjing-sheet(final).xlsx", type="str")
    parser.add_option("--mapping_sheet", dest="mapping_sheet", default="final", type="str")
    parser.add_option("--mapping_groups", dest="mapping_groups", default="auto", type="str")
    parser.add_option("--s3_use_severity", dest="s3_use_severity", default=1, type="int")
    parser.add_option("--s3_severity_csv", dest="s3_severity_csv", default="./result_patient_severity_v2/patient_severity_labels.csv", type="str")
    parser.add_option("--s3_unknown_sev_as", dest="s3_unknown_sev_as", default=1, type="int")
    parser.add_option("--s3_sev_k_mild", dest="s3_sev_k_mild", default=4, type="int")
    parser.add_option("--s3_sev_k_moderate", dest="s3_sev_k_moderate", default=7, type="int")
    parser.add_option("--s3_sev_k_severe", dest="s3_sev_k_severe", default=10, type="int")
    parser.add_option("--s3_sev_target_mild", dest="s3_sev_target_mild", default=4.0, type="float")
    parser.add_option("--s3_sev_target_moderate", dest="s3_sev_target_moderate", default=7.0, type="float")
    parser.add_option("--s3_sev_target_severe", dest="s3_sev_target_severe", default=10.0, type="float")
    parser.add_option("--s3_report_severity_abnormal_stats", dest="s3_report_severity_abnormal_stats", default=1, type="int")
    parser.add_option("--s3_save_abnormal_region_csv", dest="s3_save_abnormal_region_csv", default=1, type="int")
    parser.add_option("--log_dir", dest="log_dir", default="./logs", type="str")
    parser.add_option("--log_file", dest="log_file", default="", type="str")
    parser.add_option("--log_level", dest="log_level", default="INFO", type="str")
    parser.add_option("--log_capture_stdio", dest="log_capture_stdio", default=1, type="int")
    (config, args) = parser.parse_args()
    normalize_dataset_config(config)

    os.environ["CUDA_VISIBLE_DEVICES"] = config.gpu
    logger, log_path = setup_logging(
        "stage3",
        config=config,
        log_dir=config.log_dir,
        log_file=config.log_file,
        level=config.log_level,
        capture_stdio=bool(int(config.log_capture_stdio)),
    )
    config.log_path = log_path
    log_run_info(logger, config)

    config.base_unique_name = config.unique_name
    config.dataloader_worker_init_fn = default_worker_init_fn()
    configure_reproducibility(config.seed, deterministic_strict=bool(int(config.deterministic_strict)))

    fold_start = int(max(0, config.fold_start))
    fold_end = min(5, fold_start + int(max(1, config.num_folds)))
    case_group = getattr(config, "case_group", "BD")
    all_severity_abn_stats = []
    for fold in range(fold_start, fold_end):
        stats = run_stage3_for_fold(config, fold)
        print(f"[Stage3][Fold{fold}] Test stats: {stats}")
        if stats.get("severity_abnormal_region_stats"):
            all_severity_abn_stats.append(stats["severity_abnormal_region_stats"])
    if all_severity_abn_stats:
        merged = merge_abnormal_region_count_stats(all_severity_abn_stats)
        print(format_abnormal_region_count_stats(
            f"\n=== Stage3 Test abnormal region count by {case_group} severity (all folds) ===",
            merged,
        ))
