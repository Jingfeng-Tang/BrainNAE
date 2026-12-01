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
from stage_train_qwen_common import (
    configure_reproducibility,
    cosine_lr_scheduler_with_warmup,
    ensure_dir,
    make_loader,
    make_torch_generator,
    default_worker_init_fn,
    validate_stage14,
)


def normalize_s1_early_stop_metric(metric_name):
    key = str(metric_name).strip().lower()
    alias = {
        "val_loss": "val_loss",
        "loss": "val_loss",
        "acc": "Acc",
        "auc": "AUC",
        "bmac": "BMAC",
    }
    if key not in alias:
        raise ValueError("Invalid --s1_early_stop_metric. Use one of: val_loss, Acc, AUC, BMAC")
    return alias[key]


def is_s1_metric_better(current_value, best_value, monitor_mode):
    if monitor_mode == "min":
        return current_value < best_value
    return current_value > best_value


def get_s1_monitor_value(metric_key, val_loss, val_metrics):
    if metric_key == "val_loss":
        return float(val_loss), "ValLoss", "min"
    return float(val_metrics[metric_key]), f"Val{metric_key}", "max"


def run_stage1_for_fold(config, fold_num):
    device = "cuda"
    fold_seed = int(config.seed) + int(fold_num)
    configure_reproducibility(fold_seed, deterministic_strict=bool(int(config.deterministic_strict)))

    config.flag = fold_num
    config.num_class = 2
    config.fold_seed = fold_seed
    config.unique_name = f"{config.base_unique_name}_fold{fold_num}"

    trainset = BDDataset(config.data_path, mode="train", flag=fold_num, config=config)
    valset = BDDataset(config.data_path, mode="val", flag=fold_num, config=config)
    testset = BDDataset(config.data_path, mode="test", flag=fold_num, config=config)

    train_loader = make_loader(
        trainset, config.batch_size, True, config.num_workers_train, True,
        worker_init_fn=config.dataloader_worker_init_fn,
        generator=make_torch_generator(fold_seed + 11),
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

    optimizer = optim.AdamW([
        {"params": model.get_node_encoder_params(), "lr": config.lr},
        {"params": model.get_classifier_1_params(), "lr": config.lr},
        {"params": model.get_n2g_1_params(), "lr": config.lr},
    ], weight_decay=0.01)

    criterion_ce = nn.CrossEntropyLoss().to(device)
    cp_dir = os.path.join(config.cp_path, config.dataset, config.unique_name)
    ensure_dir(cp_dir)
    best_ckpt = os.path.join(cp_dir, "best_state1.pth")
    writer = SummaryWriter(cp_dir)

    monitor_key = normalize_s1_early_stop_metric(getattr(config, "s1_early_stop_metric", "val_loss"))
    best_monitor_value = float("inf") if monitor_key == "val_loss" else float("-inf")
    monitor_mode = "min" if monitor_key == "val_loss" else "max"
    monitor_display = "ValLoss" if monitor_key == "val_loss" else f"Val{monitor_key}"
    print(f"[Stage1][Fold{fold_num}] early-stop monitor: {monitor_display} ({monitor_mode})")

    best_test_metrics = {"BMAC": 0.0, "Acc": 0.0, "AUC": 0.0, "Sens": 0.0, "Spec": 0.0, "F1": 0.0}
    patience_counter = 0
    min_epoch_s1 = int(config.min_epoch_s1)
    patience_s1 = int(config.patience_s1)
    max_epoch_s1 = int(config.max_epoch_s1)

    for epoch in range(max_epoch_s1):
        model.train()
        current_lrs = cosine_lr_scheduler_with_warmup(
            optimizer, epoch=epoch, warmup_epoch=int(config.warmup_epoch),
            max_epoch=max_epoch_s1, min_lr_ratio=float(config.lr_min_ratio)
        )
        train_loss_sum = 0.0
        train_num_samples = 0
        for data, label in train_loader:
            x = data.float().to(device, non_blocking=True)
            y = label.long().to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x, state=1)
            loss = criterion_ce(logits, y)
            loss.backward()
            optimizer.step()
            bsz = int(y.size(0))
            train_loss_sum += float(loss.item()) * bsz
            train_num_samples += bsz

        avg_train_loss = train_loss_sum / max(train_num_samples, 1)
        val_loss, val_metrics = validate_stage14(model, val_loader, criterion_ce, state=1, device=device)
        early_stop_active = (epoch + 1) >= min_epoch_s1
        lr_text = ", ".join([f"g{i}:{lr:.6f}" for i, lr in enumerate(current_lrs)])
        writer.add_scalar("Stage1/TrainLoss", avg_train_loss, epoch + 1)
        writer.add_scalar("Stage1/ValLoss", val_loss, epoch + 1)
        writer.add_scalar("Stage1/ValAcc", val_metrics["Acc"], epoch + 1)
        writer.add_scalar("Stage1/ValAUC", val_metrics["AUC"], epoch + 1)
        writer.add_scalar("Stage1/ValBMAC", val_metrics["BMAC"], epoch + 1)
        current_monitor_value, current_monitor_name, _ = get_s1_monitor_value(monitor_key, val_loss, val_metrics)
        writer.add_scalar("Stage1/ValMonitor", current_monitor_value, epoch + 1)
        for i, lr in enumerate(current_lrs):
            writer.add_scalar(f"Stage1/LR/group{i}", lr, epoch + 1)

        if early_stop_active and is_s1_metric_better(current_monitor_value, best_monitor_value, monitor_mode):
            best_monitor_value = current_monitor_value
            torch.save(model.state_dict(), best_ckpt)
            _, test_metrics = validate_stage14(model, test_loader, criterion_ce, state=1, device=device)
            best_test_metrics = test_metrics
            patience_counter = 0
            print(
                f"  >>> new best | {current_monitor_name} {best_monitor_value:.4f} | ValAcc {val_metrics['Acc']:.4f} | "
                f"TestAcc {test_metrics['Acc']:.4f} | TestAUC {test_metrics['AUC']:.4f}"
            )
        else:
            if early_stop_active:
                patience_counter += 1
            else:
                patience_counter = 0

        patience_left = max(patience_s1 - patience_counter, 0) if early_stop_active else patience_s1
        writer.add_scalar("Stage1/EarlyStopPatienceCounter", patience_counter, epoch + 1)
        print(
            f"[Stage1][Fold{fold_num}] Epoch {epoch + 1}/{max_epoch_s1} | "
            f"TrainLoss {avg_train_loss:.4f} | ValLoss {val_loss:.4f} | "
            f"ValAcc {val_metrics['Acc']:.4f} | ValAUC {val_metrics['AUC']:.4f} | "
            f"{current_monitor_name} {current_monitor_value:.4f} | "
            f"ES {'ON' if early_stop_active else f'OFF(<{min_epoch_s1})'} | "
            f"Patience {patience_counter}/{patience_s1} (left {patience_left}) | "
            f"LR [{lr_text}]"
        )

        early_stop_triggered = early_stop_active and (patience_counter >= patience_s1)
        max_epoch_triggered = (epoch + 1) >= max_epoch_s1

        if early_stop_triggered or max_epoch_triggered:
            stop_reason = "early_stop_patience" if early_stop_triggered else "reach_max_epoch"
            print(
                f"[Stage1][Fold{fold_num}] stop at epoch {epoch + 1}/{max_epoch_s1} | "
                f"reason={stop_reason} | best {monitor_display} {best_monitor_value:.4f}"
            )
            break

    writer.close()
    del model
    torch.cuda.empty_cache()
    return best_test_metrics


if __name__ == "__main__":
    parser = OptionParser()
    parser.add_option("--gpu", dest="gpu", default="7", type="str")
    parser.add_option("--seed", dest="seed", default=29, type="int")
    parser.add_option("--deterministic_strict", dest="deterministic_strict", default=1, type="int")
    # parser.add_option("--dataset", dest="dataset", default="bddataset", type="str")
    parser.add_option("--dataset", dest="dataset", default="mdddataset", type="str")
    parser.add_option("--diagnosis_task", dest="diagnosis_task", default="auto", type="str")
    parser.add_option("--dataset_prefix", dest="dataset_prefix", default="", type="str")
    parser.add_option("--data-path", dest="data_path", default="/path/to/private_dataset/", type="str")
    parser.add_option("--cp_path", dest="cp_path", default="./checkpoint/", type="str")
    parser.add_option("--unique_name", dest="unique_name", default="NLAE_Stage1", type="str")
    parser.add_option("--emb_path", dest="emb_path", default="./qwen3_brain_embeddings.pt", type="str")
    parser.add_option("--batch_size", dest="batch_size", default=16, type="int")
    parser.add_option("--lr", dest="lr", default=0.0001, type="float")
    parser.add_option("--warmup_epoch", dest="warmup_epoch", default=5, type="int")
    parser.add_option("--max_epoch_s1", dest="max_epoch_s1", default=100, type="int")
    parser.add_option("--min_epoch_s1", dest="min_epoch_s1", default=10, type="int")
    parser.add_option("--patience_s1", dest="patience_s1", default=33, type="int")
    parser.add_option("--s1_early_stop_metric", dest="s1_early_stop_metric", default="Acc", type="str") #11
    parser.add_option("--lr_min_ratio", dest="lr_min_ratio", default=0.1, type="float")
    parser.add_option("--diag_label_smoothing", dest="diag_label_smoothing", default=0.02, type="float")
    parser.add_option("--diag_max_class_weight", dest="diag_max_class_weight", default=5.0, type="float")
    parser.add_option("--diag_use_class_weight", dest="diag_use_class_weight", default=1, type="int")
    parser.add_option("--diag_weight_activate_ratio", dest="diag_weight_activate_ratio", default=1.15, type="float")
    parser.add_option("--max_grad_norm", dest="max_grad_norm", default=3.0, type="float")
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
        "stage1",
        config=config,
        log_dir=config.log_dir,
        log_file=config.log_file,
        level=config.log_level,
        capture_stdio=bool(int(config.log_capture_stdio)),
    )
    config.log_path = log_path
    log_run_info(logger, config)

    configure_reproducibility(config.seed, deterministic_strict=bool(int(config.deterministic_strict)))
    config.base_unique_name = config.unique_name
    config.dataloader_worker_init_fn = default_worker_init_fn()

    all_metrics = {"BMAC": [], "Acc": [], "AUC": [], "Sens": [], "Spec": [], "F1": []}
    fold_start = int(max(0, config.fold_start))
    fold_end = min(5, fold_start + int(max(1, config.num_folds)))
    for fold in range(fold_start, fold_end):
        metrics = run_stage1_for_fold(config, fold)
        for k in all_metrics:
            all_metrics[k].append(metrics.get(k, 0.0))

    print("\n=== Stage1 Summary ===")
    for k in ["BMAC", "Acc", "AUC", "Sens", "Spec", "F1"]:
        vals = all_metrics[k]
        print(f"{k}: mean={float(np.mean(vals)):.4f}, std={float(np.std(vals)):.4f}, folds={[round(v, 4) for v in vals]}")
