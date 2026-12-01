import os

import numpy as np
import torch
import torch.nn as nn
from optparse import OptionParser
from torch import optim
from torch.utils.tensorboard import SummaryWriter

from BNet_qwen import NLAE
from bd_dataset import BDDataset, normalize_dataset_config
from concept_dataset import aal116_en as concept_bd_dict
from logging_utils import log_run_info, setup_logging
from train_stage3 import attach_severity_to_datasets
from stage_train_qwen_common import (
    collect_abnormal_region_predictions_by_severity,
    configure_reproducibility,
    cosine_lr_scheduler_with_warmup,
    default_worker_init_fn,
    ensure_dir,
    format_abnormal_region_count_stats,
    make_loader,
    make_torch_generator,
    merge_abnormal_region_count_stats,
    safe_load_state_dict,
    validate_stage14,
)


def normalize_s4_early_stop_metric(metric_name):
    key = str(metric_name).strip().lower()
    alias = {
        "val_loss": "val_loss",
        "loss": "val_loss",
        "acc": "Acc",
        "auc": "AUC",
        "bmac": "BMAC",
    }
    if key not in alias:
        raise ValueError(
            "Invalid --s4_early_stop_metric. Use one of: val_loss, Acc, AUC, BMAC"
        )
    return alias[key]


def is_s4_metric_better(current_value, best_value, monitor_mode):
    if monitor_mode == "min":
        return current_value < best_value
    return current_value > best_value


def get_s4_monitor_value(metric_key, val_loss, val_metrics):
    if metric_key == "val_loss":
        return float(val_loss), "ValLoss", "min"
    return float(val_metrics[metric_key]), f"Val{metric_key}", "max"


def resolve_stage3_ckpt(config, fold_num):
    if config.init_ckpt:
        path = config.init_ckpt
        return path.replace("_fold0", f"_fold{fold_num}") if "_fold0" in path else path
    prev_name = f"{config.prev_unique_name}_fold{fold_num}"
    cp_dir = os.path.join(config.cp_path, config.dataset, prev_name)
    return os.path.join(cp_dir, "best_state3.pth")


def run_stage4_for_fold(config, fold_num):
    device = "cuda"
    case_group = getattr(config, "case_group", "BD")
    fold_seed = int(config.seed) + int(fold_num)
    configure_reproducibility(fold_seed, deterministic_strict=bool(int(config.deterministic_strict)))

    config.flag = fold_num
    config.num_class = 2
    config.fold_seed = fold_seed
    config.unique_name = f"{config.base_unique_name}_fold{fold_num}"
    enable_abnormal_report = bool(int(getattr(config, "s4_predict_abnormal_regions", 1)))
    if enable_abnormal_report:
        # Reuse Stage3 severity attachment logic. BDDataset needs real sample indices
        # and standard ids to stratify abnormal region counts by severity.
        config.return_index = 1
        config.use_dataset_standard_ids = 1
        config.s3_severity_csv = getattr(config, "s4_severity_csv", "./anonymized_private_data/severity_labels.csv")
        config.s3_unknown_sev_as = getattr(config, "s4_unknown_sev_as", 1)

    trainset = BDDataset(config.data_path, mode="train", flag=fold_num, config=config)
    valset = BDDataset(config.data_path, mode="val", flag=fold_num, config=config)
    testset = BDDataset(config.data_path, mode="test", flag=fold_num, config=config)
    if enable_abnormal_report:
        attach_severity_to_datasets(trainset, valset, testset, config)

    train_loader = make_loader(
        trainset, config.batch_size, True, config.num_workers_train, True,
        worker_init_fn=config.dataloader_worker_init_fn,
        generator=make_torch_generator(fold_seed + 44),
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

    stage3_ckpt = resolve_stage3_ckpt(config, fold_num)
    if not os.path.isfile(stage3_ckpt):
        raise FileNotFoundError(f"Stage4 needs Stage3 checkpoint, not found: {stage3_ckpt}")
    model.load_state_dict(safe_load_state_dict(stage3_ckpt, device=device))
    print(f"[Stage4][Fold{fold_num}] loaded Stage3 checkpoint: {stage3_ckpt}")

    optimizer = optim.AdamW([
        {"params": model.get_node_encoder_params(), "lr": config.lr * float(config.s4_node_lr_scale)},
        {"params": model.get_n2g_4_params(), "lr": config.lr},
        {"params": model.get_classifier_4_params(), "lr": config.lr},
    ], weight_decay=0.01)

    criterion_ce = nn.CrossEntropyLoss().to(device)

    cp_dir = os.path.join(config.cp_path, config.dataset, config.unique_name)
    ensure_dir(cp_dir)
    best_ckpt = os.path.join(cp_dir, "best_state4.pth")
    writer = SummaryWriter(cp_dir)

    stage3_severity_abn_stats = None
    stage3_severity_abn_csv = ""
    if enable_abnormal_report and bool(int(getattr(config, "s4_report_stage3_abnormal_regions", 1))):
        if bool(int(getattr(config, "s4_save_abnormal_region_csv", 1))):
            stage3_severity_abn_csv = os.path.join(
                cp_dir, "test_abnormal_regions_by_severity_stage3_checkpoint.csv"
            )
        stage3_severity_abn_stats = collect_abnormal_region_predictions_by_severity(
            model=model,
            dataloader=test_loader,
            device=device,
            severity_id_by_real_idx=testset.severity_id_by_real_idx,
            severity_known_by_real_idx=getattr(testset, "severity_known_by_real_idx", None),
            output_csv_path=stage3_severity_abn_csv if stage3_severity_abn_csv else None,
            concept_keys=getattr(model, "concept_keys", None),
        )
        print(format_abnormal_region_count_stats(
            f"[Stage4][Fold{fold_num}] Stage3 checkpoint test abnormal region count by {case_group} severity",
            stage3_severity_abn_stats,
        ))
        if stage3_severity_abn_csv:
            print(f"[Stage4][Fold{fold_num}] Stage3 checkpoint abnormal region csv: {stage3_severity_abn_csv}")

    monitor_key = normalize_s4_early_stop_metric(config.s4_early_stop_metric)
    best_monitor_value = float("inf") if monitor_key == "val_loss" else float("-inf")
    monitor_mode = "min" if monitor_key == "val_loss" else "max"
    monitor_display = "ValLoss" if monitor_key == "val_loss" else f"Val{monitor_key}"
    print(f"[Stage4][Fold{fold_num}] early-stop monitor: {monitor_display} ({monitor_mode})")

    best_test_metrics = {"BMAC": 0.0, "Acc": 0.0, "AUC": 0.0, "Sens": 0.0, "Spec": 0.0, "F1": 0.0}
    saved_any = False
    patience_counter = 0
    min_epoch_s4 = int(config.s4_min_epoch)
    patience_s4 = int(config.patience_s4)
    max_epoch_s4 = int(config.max_epoch_s4)

    for epoch in range(max_epoch_s4):
        model.train()
        current_lrs = cosine_lr_scheduler_with_warmup(
            optimizer, epoch=epoch, warmup_epoch=int(config.warmup_epoch),
            max_epoch=max_epoch_s4, min_lr_ratio=float(config.lr_min_ratio)
        )

        train_loss_sum = 0.0
        train_num_samples = 0
        for batch in train_loader:
            data, label = batch[:2]
            x = data.float().to(device, non_blocking=True)
            y = label.long().to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x, state=4)
            loss = criterion_ce(logits, y)
            loss.backward()
            optimizer.step()
            bsz = int(y.size(0))
            train_loss_sum += float(loss.item()) * bsz
            train_num_samples += bsz

        avg_train_loss = train_loss_sum / max(train_num_samples, 1)
        val_loss, val_metrics = validate_stage14(model, val_loader, criterion_ce, state=4, device=device)
        early_stop_active = (epoch + 1) >= min_epoch_s4
        lr_text = ", ".join([f"g{i}:{lr:.6f}" for i, lr in enumerate(current_lrs)])
        writer.add_scalar("Stage4/TrainLoss", avg_train_loss, epoch + 1)
        writer.add_scalar("Stage4/ValLoss", val_loss, epoch + 1)
        writer.add_scalar("Stage4/ValAcc", val_metrics["Acc"], epoch + 1)
        writer.add_scalar("Stage4/ValAUC", val_metrics["AUC"], epoch + 1)
        writer.add_scalar("Stage4/ValBMAC", val_metrics["BMAC"], epoch + 1)
        current_monitor_value, current_monitor_name, _ = get_s4_monitor_value(monitor_key, val_loss, val_metrics)
        writer.add_scalar("Stage4/ValMonitor", current_monitor_value, epoch + 1)
        for i, lr in enumerate(current_lrs):
            writer.add_scalar(f"Stage4/LR/group{i}", lr, epoch + 1)

        if early_stop_active and is_s4_metric_better(current_monitor_value, best_monitor_value, monitor_mode):
            best_monitor_value = current_monitor_value
            torch.save(model.state_dict(), best_ckpt)
            saved_any = True
            _, test_metrics = validate_stage14(model, test_loader, criterion_ce, state=4, device=device)
            best_test_metrics = test_metrics
            patience_counter = 0
            print(
                f"  >>> new best | {current_monitor_name} {best_monitor_value:.4f} | "
                f"TestAcc {test_metrics['Acc']:.4f} | TestAUC {test_metrics['AUC']:.4f}"
            )
        else:
            if early_stop_active:
                patience_counter += 1
            else:
                patience_counter = 0

        patience_left = max(patience_s4 - patience_counter, 0) if early_stop_active else patience_s4
        writer.add_scalar("Stage4/EarlyStopPatienceCounter", patience_counter, epoch + 1)
        print(
            f"[Stage4][Fold{fold_num}] Epoch {epoch + 1}/{max_epoch_s4} | "
            f"TrainLoss {avg_train_loss:.4f} | ValLoss {val_loss:.4f} | "
            f"ValAcc {val_metrics['Acc']:.4f} | ValAUC {val_metrics['AUC']:.4f} | "
            f"{current_monitor_name} {current_monitor_value:.4f} | "
            f"ES {'ON' if early_stop_active else f'OFF(<{min_epoch_s4})'} | "
            f"Patience {patience_counter}/{patience_s4} (left {patience_left}) | "
            f"LR [{lr_text}]"
        )

        early_stop_triggered = early_stop_active and (patience_counter >= patience_s4)
        max_epoch_triggered = (epoch + 1) >= max_epoch_s4

        if early_stop_triggered or max_epoch_triggered:
            stop_reason = "early_stop_patience" if early_stop_triggered else "reach_max_epoch"
            print(
                f"[Stage4][Fold{fold_num}] stop at epoch {epoch + 1}/{max_epoch_s4} | "
                f"reason={stop_reason} | best {monitor_display} {best_monitor_value:.4f}"
            )
            break

    stage4_severity_abn_stats = None
    stage4_severity_abn_csv = ""
    if enable_abnormal_report:
        if saved_any and os.path.isfile(best_ckpt):
            model.load_state_dict(safe_load_state_dict(best_ckpt, device=device))
            print(f"[Stage4][Fold{fold_num}] loaded best Stage4 checkpoint for abnormal region report: {best_ckpt}")
        else:
            print(
                f"[Stage4][Fold{fold_num}][WARN] no saved best Stage4 checkpoint in this run; "
                "using current model for abnormal region report."
            )
        if bool(int(getattr(config, "s4_save_abnormal_region_csv", 1))):
            stage4_severity_abn_csv = os.path.join(
                cp_dir, "test_abnormal_regions_by_severity_stage4_checkpoint.csv"
            )
        stage4_severity_abn_stats = collect_abnormal_region_predictions_by_severity(
            model=model,
            dataloader=test_loader,
            device=device,
            severity_id_by_real_idx=testset.severity_id_by_real_idx,
            severity_known_by_real_idx=getattr(testset, "severity_known_by_real_idx", None),
            output_csv_path=stage4_severity_abn_csv if stage4_severity_abn_csv else None,
            concept_keys=getattr(model, "concept_keys", None),
        )
        print(format_abnormal_region_count_stats(
            f"[Stage4][Fold{fold_num}] Stage4 checkpoint test abnormal region count by {case_group} severity",
            stage4_severity_abn_stats,
        ))
        if stage4_severity_abn_csv:
            print(f"[Stage4][Fold{fold_num}] Stage4 checkpoint abnormal region csv: {stage4_severity_abn_csv}")

    writer.close()
    del model
    torch.cuda.empty_cache()
    best_test_metrics["stage3_severity_abnormal_region_stats"] = stage3_severity_abn_stats
    best_test_metrics["stage3_severity_abnormal_region_csv"] = stage3_severity_abn_csv
    best_test_metrics["stage4_severity_abnormal_region_stats"] = stage4_severity_abn_stats
    best_test_metrics["stage4_severity_abnormal_region_csv"] = stage4_severity_abn_csv
    return best_test_metrics


if __name__ == "__main__":
    parser = OptionParser()
    parser.add_option("--gpu", dest="gpu", default="7", type="str")
    parser.add_option("--seed", dest="seed", default=29, type="int")
    parser.add_option("--deterministic_strict", dest="deterministic_strict", default=1, type="int")
    parser.add_option("--dataset", dest="dataset", default="bddataset", type="str")
    parser.add_option("--diagnosis_task", dest="diagnosis_task", default="auto", type="str")
    parser.add_option("--dataset_prefix", dest="dataset_prefix", default="", type="str")
    parser.add_option("--data-path", dest="data_path", default="/path/to/private_dataset/", type="str")
    parser.add_option("--cp_path", dest="cp_path", default="./checkpoint/", type="str")
    parser.add_option("--unique_name", dest="unique_name", default="NLAE_Stage4", type="str")
    parser.add_option("--prev_unique_name", dest="prev_unique_name", default="NLAE_Stage3", type="str")
    parser.add_option("--emb_path", dest="emb_path", default="./qwen3_brain_embeddings.pt", type="str")
    parser.add_option("--init_ckpt", dest="init_ckpt", default="", type="str")
    parser.add_option("--batch_size", dest="batch_size", default=16, type="int")
    parser.add_option("--lr", dest="lr", default=0.0001, type="float")
    parser.add_option("--warmup_epoch", dest="warmup_epoch", default=5, type="int")
    parser.add_option("--max_epoch_s4", dest="max_epoch_s4", default=100, type="int")
    parser.add_option("--s4_min_epoch", dest="s4_min_epoch", default=10, type="int")
    parser.add_option("--patience_s4", dest="patience_s4", default=33, type="int")
    parser.add_option("--s4_early_stop_metric", dest="s4_early_stop_metric", default="Acc", type="str")
    parser.add_option("--s4_node_lr_scale", dest="s4_node_lr_scale", default=1.0, type="float")
    parser.add_option("--lr_min_ratio", dest="lr_min_ratio", default=0.1, type="float") #44
    parser.add_option("--max_grad_norm", dest="max_grad_norm", default=3.0, type="float")
    parser.add_option("--diag_label_smoothing", dest="diag_label_smoothing", default=0.02, type="float")
    parser.add_option("--diag_max_class_weight", dest="diag_max_class_weight", default=5.0, type="float")
    parser.add_option("--diag_use_class_weight", dest="diag_use_class_weight", default=1, type="int")
    parser.add_option("--diag_weight_activate_ratio", dest="diag_weight_activate_ratio", default=1.15, type="float")
    parser.add_option("--s4_predict_abnormal_regions", dest="s4_predict_abnormal_regions", default=1, type="int")
    parser.add_option("--s4_report_stage3_abnormal_regions", dest="s4_report_stage3_abnormal_regions", default=1, type="int")
    parser.add_option("--s4_save_abnormal_region_csv", dest="s4_save_abnormal_region_csv", default=1, type="int")
    parser.add_option("--s4_severity_csv", dest="s4_severity_csv", default="./anonymized_private_data/severity_labels.csv", type="str")
    parser.add_option("--s4_unknown_sev_as", dest="s4_unknown_sev_as", default=1, type="int")
    parser.add_option("--mapping_xlsx", dest="mapping_xlsx", default="./anonymized_private_data/mapping.xlsx", type="str")
    parser.add_option("--mapping_sheet", dest="mapping_sheet", default="final", type="str")
    parser.add_option("--mapping_groups", dest="mapping_groups", default="auto", type="str")
    parser.add_option("--num_workers_train", dest="num_workers_train", default=4, type="int")
    parser.add_option("--num_workers_eval", dest="num_workers_eval", default=2, type="int")
    parser.add_option("--pin_memory", dest="pin_memory", default=1, type="int")
    parser.add_option("--persistent_workers", dest="persistent_workers", default=1, type="int")
    parser.add_option("--prefetch_factor", dest="prefetch_factor", default=2, type="int")
    parser.add_option("--num_folds", dest="num_folds", default=5, type="int")
    parser.add_option("--fold_start", dest="fold_start", default=0, type="int")
    parser.add_option("--log_dir", dest="log_dir", default="./logs", type="str")
    parser.add_option("--log_file", dest="log_file", default="", type="str")
    parser.add_option("--log_level", dest="log_level", default="INFO", type="str")
    parser.add_option("--log_capture_stdio", dest="log_capture_stdio", default=1, type="int")
    (config, args) = parser.parse_args()
    normalize_dataset_config(config)

    os.environ["CUDA_VISIBLE_DEVICES"] = config.gpu
    logger, log_path = setup_logging(
        "stage4",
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

    all_metrics = {"BMAC": [], "Acc": [], "AUC": [], "Sens": [], "Spec": [], "F1": []}
    all_stage3_severity_abn_stats = []
    all_stage4_severity_abn_stats = []
    case_group = getattr(config, "case_group", "BD")
    fold_start = int(max(0, config.fold_start))
    fold_end = min(5, fold_start + int(max(1, config.num_folds)))
    for fold in range(fold_start, fold_end):
        metrics = run_stage4_for_fold(config, fold)
        for k in all_metrics:
            all_metrics[k].append(metrics.get(k, 0.0))
        if metrics.get("stage3_severity_abnormal_region_stats"):
            all_stage3_severity_abn_stats.append(metrics["stage3_severity_abnormal_region_stats"])
        if metrics.get("stage4_severity_abnormal_region_stats"):
            all_stage4_severity_abn_stats.append(metrics["stage4_severity_abnormal_region_stats"])

    print("\n=== Stage4 Summary ===")
    for k in ["BMAC", "Acc", "AUC", "Sens", "Spec", "F1"]:
        vals = all_metrics[k]
        print(f"{k}: mean={float(np.mean(vals)):.4f}, std={float(np.std(vals)):.4f}, folds={[round(v, 4) for v in vals]}")
    if all_stage3_severity_abn_stats:
        merged_stage3 = merge_abnormal_region_count_stats(all_stage3_severity_abn_stats)
        print(format_abnormal_region_count_stats(
            f"\n=== Stage3 checkpoint test abnormal region count by {case_group} severity (all folds) ===",
            merged_stage3,
        ))
    if all_stage4_severity_abn_stats:
        merged_stage4 = merge_abnormal_region_count_stats(all_stage4_severity_abn_stats)
        print(format_abnormal_region_count_stats(
            f"\n=== Stage4 checkpoint test abnormal region count by {case_group} severity (all folds) ===",
            merged_stage4,
        ))
