import os

import torch
import torch.nn.functional as F
from optparse import OptionParser
from torch import optim
from torch.utils.tensorboard import SummaryWriter

from BNet_qwen import NLAE
from bd_dataset import normalize_dataset_config
from concept_dataset import aal116_en as concept_bd_dict
from hc_dataset import HCDataset
from logging_utils import log_run_info, setup_logging
from stage_train_qwen_common import (
    configure_reproducibility,
    cosine_lr_scheduler_with_warmup,
    default_worker_init_fn,
    ensure_dir,
    make_loader,
    make_torch_generator,
    safe_load_state_dict,
)


def resolve_stage1_ckpt(config, fold_num):
    if config.init_ckpt:
        path = config.init_ckpt
        return path.replace("_fold0", f"_fold{fold_num}") if "_fold0" in path else path
    prev_name = f"{config.prev_unique_name}_fold{fold_num}"
    cp_dir = os.path.join(config.cp_path, config.dataset, prev_name)
    return os.path.join(cp_dir, "best_state1.pth")


def compute_state2_align_loss_stage2_only(img_feats, text_feats,
                                          s2_margin=0.20, s2_margin_weight=0.5,
                                          s2_align_target=0.82, s2_align_ceiling=0.88,
                                          s2_band_weight=1.0):
    """
    Stage2 (HC-only) objective:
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
        "img_std": float(torch.std(img_feats, dim=0, unbiased=False).mean().item()),
        "loss_band": float(loss_band.item()),
        "loss_margin": float(loss_margin.item()),
        "ratio_below_target": float((sim_normal < float(s2_align_target)).float().mean().item()),
        "ratio_above_ceiling": float((sim_normal > float(s2_align_ceiling)).float().mean().item()),
    }
    return total, metrics


def validate_stage2_local(model, dataloader,
                          s2_margin=0.20, s2_margin_weight=0.5,
                          s2_align_target=0.82, s2_align_ceiling=0.88,
                          s2_band_weight=1.0,
                          device="cuda"):
    model.eval()
    val_loss_sum = 0.0
    num_samples = 0
    count = 0
    stats_sum = {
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
            loss, metrics = compute_state2_align_loss_stage2_only(
                img_feats, text_feats,
                s2_margin=s2_margin,
                s2_margin_weight=s2_margin_weight,
                s2_align_target=s2_align_target,
                s2_align_ceiling=s2_align_ceiling,
                s2_band_weight=s2_band_weight
            )
            bsz = int(x.size(0))
            val_loss_sum += float(loss.item()) * bsz
            num_samples += bsz
            for k in stats_sum:
                stats_sum[k] += metrics[k]
            count += 1
    if count == 0:
        return 0.0, {k: 0.0 for k in stats_sum}
    avg_stats = {k: stats_sum[k] / float(count) for k in stats_sum}
    return val_loss_sum / float(max(num_samples, 1)), avg_stats


def run_stage2_for_fold(config, fold_num):
    device = "cuda"
    fold_seed = int(config.seed) + int(fold_num)
    configure_reproducibility(fold_seed, deterministic_strict=bool(int(config.deterministic_strict)))

    config.flag = fold_num
    config.num_class = 2
    config.unique_name = f"{config.base_unique_name}_fold{fold_num}"

    trainset = HCDataset(config.data_path, mode="train", flag=fold_num, config=config)
    valset = HCDataset(config.data_path, mode="val", flag=fold_num, config=config)
    testset = HCDataset(config.data_path, mode="test", flag=fold_num, config=config)

    train_loader = make_loader(
        trainset, config.batch_size, True, config.num_workers_train, True,
        worker_init_fn=config.dataloader_worker_init_fn,
        generator=make_torch_generator(fold_seed + 22),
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

    stage1_ckpt = resolve_stage1_ckpt(config, fold_num)
    if not os.path.isfile(stage1_ckpt):
        raise FileNotFoundError(f"Stage2 needs Stage1 checkpoint, not found: {stage1_ckpt}")
    model.load_state_dict(safe_load_state_dict(stage1_ckpt, device=device))
    print(f"[Stage2][Fold{fold_num}] loaded Stage1 checkpoint: {stage1_ckpt}")

    freeze_node = bool(int(getattr(config, "s2_freeze_node", 1)))
    if freeze_node:
        for p in model.get_node_encoder_params():
            p.requires_grad = False
        optimizer = optim.AdamW([
            {"params": model.get_alignment_params(), "lr": config.lr * float(config.s2_align_lr_scale)},
        ], weight_decay=0.01)
    else:
        for p in model.get_node_encoder_params():
            p.requires_grad = True
        optimizer = optim.AdamW([
            {"params": model.get_node_encoder_params(), "lr": config.lr * float(config.s2_node_lr_scale)},
            {"params": model.get_alignment_params(), "lr": config.lr * float(config.s2_align_lr_scale)},
        ], weight_decay=0.01)

    cp_dir = os.path.join(config.cp_path, config.dataset, config.unique_name)
    ensure_dir(cp_dir)
    best_ckpt = os.path.join(cp_dir, "best_state2.pth")
    writer = SummaryWriter(cp_dir)

    print(
        f"[Stage2][Fold{fold_num}] objective: "
        f"Loss = {float(config.s2_band_weight):.3f}*L_band + {float(config.s2_margin_weight):.3f}*L_margin | "
        f"target_range=[{float(config.s2_align_target):.2f}, {float(config.s2_align_ceiling):.2f}] | "
        f"margin={float(config.s2_margin):.2f} | "
        f"freeze_node={int(freeze_node)}"
    )
    s2_earlystop_min_delta = float(getattr(config, "s2_earlystop_min_delta", 1e-4))
    s2_use_grad_clip = bool(int(getattr(config, "s2_use_grad_clip", 0)))
    s2_log_grad_norm = bool(int(getattr(config, "s2_log_grad_norm", 1)))
    print(
        f"[Stage2][Fold{fold_num}] train_control: "
        f"earlystop_min_delta={s2_earlystop_min_delta:.6f} | "
        f"use_grad_clip={int(s2_use_grad_clip)} | "
        f"max_grad_norm={float(config.max_grad_norm):.4f} | "
        f"log_grad_norm={int(s2_log_grad_norm)}"
    )

    best_val_loss = float("inf")
    best_test_stats = {
        "loss_sim_only": 0.0,
        "sim_normal": 0.0, "sim_normal_min": 0.0, "sim_normal_max": 0.0, "sim_normal_std": 0.0,
        "sim_abnormal": 0.0, "sim_abnormal_min": 0.0, "sim_abnormal_max": 0.0, "sim_abnormal_std": 0.0,
        "sim_gap": 0.0, "sim_gap_min": 0.0, "sim_gap_max": 0.0, "sim_gap_std": 0.0,
        "sim_max_normal": 0.0, "img_std": 0.0,
        "loss_band": 0.0, "loss_margin": 0.0,
        "ratio_below_target": 0.0, "ratio_above_ceiling": 0.0
    }
    patience_counter = 0
    saved_any = False
    min_epoch_s2 = int(config.min_epoch_s2)
    patience_s2 = int(config.patience_s2)
    max_epoch_s2 = int(config.max_epoch_s2)

    for epoch in range(max_epoch_s2):
        model.train()
        if freeze_node:
            # Keep the frozen encoder in eval mode to avoid BN/Dropout state drift.
            model.node_encoder.eval()
        cosine_lr_scheduler_with_warmup(
            optimizer, epoch=epoch, warmup_epoch=int(config.warmup_epoch),
            max_epoch=max_epoch_s2, min_lr_ratio=float(config.lr_min_ratio)
        )

        train_loss_sum = 0.0
        train_num_samples = 0
        train_count = 0
        train_grad_norm_sum = 0.0
        train_stats_sum = {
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
            "img_std": 0.0,
            "loss_band": 0.0,
            "loss_margin": 0.0,
            "ratio_below_target": 0.0,
            "ratio_above_ceiling": 0.0,
        }
        for data, _ in train_loader:
            x = data.float().to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            img_feats, text_feats = model(x, state=2)
            loss, train_metrics = compute_state2_align_loss_stage2_only(
                img_feats, text_feats,
                s2_margin=float(config.s2_margin),
                s2_margin_weight=float(config.s2_margin_weight),
                s2_align_target=float(config.s2_align_target),
                s2_align_ceiling=float(config.s2_align_ceiling),
                s2_band_weight=float(config.s2_band_weight)
            )
            loss.backward()
            if s2_use_grad_clip:
                grad_total_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), float(config.max_grad_norm)))
            elif s2_log_grad_norm:
                total_norm_sq = 0.0
                for p in model.parameters():
                    if p.grad is not None:
                        param_norm = p.grad.detach().data.norm(2)
                        total_norm_sq += float(param_norm.item()) ** 2
                grad_total_norm = total_norm_sq ** 0.5
            else:
                grad_total_norm = 0.0
            optimizer.step()
            bsz = int(x.size(0))
            train_loss_sum += float(loss.item()) * bsz
            train_num_samples += bsz
            train_count += 1
            train_grad_norm_sum += grad_total_norm
            for k in train_stats_sum:
                train_stats_sum[k] += train_metrics[k]

        avg_train_loss = train_loss_sum / max(train_num_samples, 1)
        avg_train_grad_norm = train_grad_norm_sum / max(train_count, 1)
        avg_train_stats = {k: train_stats_sum[k] / max(train_count, 1) for k in train_stats_sum}
        val_loss, val_stats = validate_stage2_local(
            model, val_loader,
            s2_margin=float(config.s2_margin),
            s2_margin_weight=float(config.s2_margin_weight),
            s2_align_target=float(config.s2_align_target),
            s2_align_ceiling=float(config.s2_align_ceiling),
            s2_band_weight=float(config.s2_band_weight),
            device=device
        )
        if freeze_node:
            lr_node = 0.0
            lr_align = float(optimizer.param_groups[0]["lr"])
        else:
            lr_node = float(optimizer.param_groups[0]["lr"])
            lr_align = float(optimizer.param_groups[1]["lr"])

        writer.add_scalar("Stage2/LRNode", lr_node, epoch + 1)
        writer.add_scalar("Stage2/LRAlign", lr_align, epoch + 1)
        writer.add_scalar("Stage2/TrainLoss", avg_train_loss, epoch + 1)
        writer.add_scalar("Stage2/ValLoss", val_loss, epoch + 1)
        writer.add_scalar("Stage2/ValSimNormal", val_stats["sim_normal"], epoch + 1)
        writer.add_scalar("Stage2/ValSimAbnormal", val_stats["sim_abnormal"], epoch + 1)
        writer.add_scalar("Stage2/ValGap", val_stats["sim_gap"], epoch + 1)
        writer.add_scalar("Stage2/ValImgStd", val_stats["img_std"], epoch + 1)
        writer.add_scalar("Stage2/TrainSimNormalStd", avg_train_stats["sim_normal_std"], epoch + 1)
        writer.add_scalar("Stage2/ValSimNormalStd", val_stats["sim_normal_std"], epoch + 1)
        writer.add_scalar("Stage2/TrainSimAbnormalStd", avg_train_stats["sim_abnormal_std"], epoch + 1)
        writer.add_scalar("Stage2/ValSimAbnormalStd", val_stats["sim_abnormal_std"], epoch + 1)
        writer.add_scalar("Stage2/TrainGapStd", avg_train_stats["sim_gap_std"], epoch + 1)
        writer.add_scalar("Stage2/ValGapStd", val_stats["sim_gap_std"], epoch + 1)
        writer.add_scalar("Stage2/TrainLossBand", avg_train_stats["loss_band"], epoch + 1)
        writer.add_scalar("Stage2/TrainLossMargin", avg_train_stats["loss_margin"], epoch + 1)
        writer.add_scalar("Stage2/TrainLossSimOnly", avg_train_stats["loss_sim_only"], epoch + 1)
        writer.add_scalar("Stage2/ValLossBand", val_stats["loss_band"], epoch + 1)
        writer.add_scalar("Stage2/ValLossMargin", val_stats["loss_margin"], epoch + 1)
        writer.add_scalar("Stage2/ValLossSimOnly", val_stats["loss_sim_only"], epoch + 1)
        writer.add_scalar("Stage2/ValRatioBelowTarget", val_stats["ratio_below_target"], epoch + 1)
        writer.add_scalar("Stage2/ValRatioAboveCeiling", val_stats["ratio_above_ceiling"], epoch + 1)
        if s2_log_grad_norm:
            writer.add_scalar("Stage2/TrainGradNorm", avg_train_grad_norm, epoch + 1)
        # Unified compare outputs across experiments.
        writer.add_scalar("Stage2Compare/LRNode", lr_node, epoch + 1)
        writer.add_scalar("Stage2Compare/LRAlign", lr_align, epoch + 1)
        writer.add_scalar("Stage2Compare/TrainLoss", avg_train_loss, epoch + 1)
        writer.add_scalar("Stage2Compare/ValLoss", val_loss, epoch + 1)
        writer.add_scalar("Stage2Compare/TrainLossSimOnly", avg_train_stats["loss_sim_only"], epoch + 1)
        writer.add_scalar("Stage2Compare/ValLossSimOnly", val_stats["loss_sim_only"], epoch + 1)
        writer.add_scalar("Stage2Compare/TrainLossBand", avg_train_stats["loss_band"], epoch + 1)
        writer.add_scalar("Stage2Compare/ValLossBand", val_stats["loss_band"], epoch + 1)
        writer.add_scalar("Stage2Compare/TrainLossMargin", avg_train_stats["loss_margin"], epoch + 1)
        writer.add_scalar("Stage2Compare/ValLossMargin", val_stats["loss_margin"], epoch + 1)
        writer.add_scalar("Stage2Compare/TrainSimNormalMean", avg_train_stats["sim_normal"], epoch + 1)
        writer.add_scalar("Stage2Compare/ValSimNormalMean", val_stats["sim_normal"], epoch + 1)
        writer.add_scalar("Stage2Compare/TrainSimNormalStd", avg_train_stats["sim_normal_std"], epoch + 1)
        writer.add_scalar("Stage2Compare/ValSimNormalStd", val_stats["sim_normal_std"], epoch + 1)
        writer.add_scalar("Stage2Compare/TrainSimAbnormalMean", avg_train_stats["sim_abnormal"], epoch + 1)
        writer.add_scalar("Stage2Compare/ValSimAbnormalMean", val_stats["sim_abnormal"], epoch + 1)
        writer.add_scalar("Stage2Compare/TrainSimAbnormalStd", avg_train_stats["sim_abnormal_std"], epoch + 1)
        writer.add_scalar("Stage2Compare/ValSimAbnormalStd", val_stats["sim_abnormal_std"], epoch + 1)
        writer.add_scalar("Stage2Compare/TrainGapMean", avg_train_stats["sim_gap"], epoch + 1)
        writer.add_scalar("Stage2Compare/ValGapMean", val_stats["sim_gap"], epoch + 1)
        writer.add_scalar("Stage2Compare/TrainGapStd", avg_train_stats["sim_gap_std"], epoch + 1)
        writer.add_scalar("Stage2Compare/ValGapStd", val_stats["sim_gap_std"], epoch + 1)
        writer.add_scalar("Stage2Compare/TrainRatioBelowTarget", avg_train_stats["ratio_below_target"], epoch + 1)
        writer.add_scalar("Stage2Compare/ValRatioBelowTarget", val_stats["ratio_below_target"], epoch + 1)
        writer.add_scalar("Stage2Compare/TrainRatioAboveCeiling", avg_train_stats["ratio_above_ceiling"], epoch + 1)
        writer.add_scalar("Stage2Compare/ValRatioAboveCeiling", val_stats["ratio_above_ceiling"], epoch + 1)
        writer.add_scalar("Stage2Compare/TrainImgStd", avg_train_stats["img_std"], epoch + 1)
        writer.add_scalar("Stage2Compare/ValImgStd", val_stats["img_std"], epoch + 1)
        if s2_log_grad_norm:
            writer.add_scalar("Stage2Compare/TrainGradNorm", avg_train_grad_norm, epoch + 1)

        early_stop_active = (epoch + 1) >= min_epoch_s2
        epoch_status = "warmup"
        if early_stop_active:
            if val_loss < (best_val_loss - s2_earlystop_min_delta):
                best_val_loss = val_loss
                torch.save(model.state_dict(), best_ckpt)
                saved_any = True
                patience_counter = 0
                epoch_status = "new_best"
            else:
                patience_counter += 1
                epoch_status = "no_improve"
        else:
            patience_counter = 0

        patience_left = max(patience_s2 - patience_counter, 0) if early_stop_active else patience_s2
        es_text = "ON" if early_stop_active else f"OFF(<{min_epoch_s2})"
        writer.add_scalar("Stage2/PatienceCounter", float(patience_counter), epoch + 1)
        writer.add_scalar("Stage2Compare/PatienceCounter", float(patience_counter), epoch + 1)
        print(
            f"[Stage2][Fold{fold_num}] Epoch {epoch + 1}/{max_epoch_s2} | "
            f"TrainLoss {avg_train_loss:.4f} | ValLoss {val_loss:.4f} | "
            f"ValSimN {val_stats['sim_normal']:.4f} | ValGap {val_stats['sim_gap']:.4f} | "
            f"ValImgStd {val_stats['img_std']:.4f} | "
            f"LR(node/align) {lr_node:.6f}/{lr_align:.6f} | "
            f"ES {es_text} | Patience {patience_counter}/{patience_s2} (left {patience_left}) | "
            f"Status {epoch_status}"
        )
        if epoch_status == "new_best":
            print(
                f"  >>> new best | ValLoss {best_val_loss:.4f} | "
                f"ValSimN {val_stats['sim_normal']:.4f} | ValGap {val_stats['sim_gap']:.4f} | "
                f"ValImgStd {val_stats['img_std']:.4f} | ckpt {best_ckpt}"
            )
        if not early_stop_active:
            continue

        if patience_counter >= patience_s2:
            print(
                f"[Stage2][Fold{fold_num}] early stop at epoch {epoch + 1} "
                f"(patience exhausted), best val loss {best_val_loss:.4f}"
            )
            break

    if not saved_any:
        # If no post-min-epoch best was saved (e.g., min_epoch_s2 > max_epoch_s2), fallback to last epoch.
        torch.save(model.state_dict(), best_ckpt)
        print(f"[Stage2][Fold{fold_num}] warning: no post-min best saved, fallback to last epoch checkpoint.")

    model.load_state_dict(safe_load_state_dict(best_ckpt, device=device))
    _, best_test_stats = validate_stage2_local(
        model, test_loader,
        s2_margin=float(config.s2_margin),
        s2_margin_weight=float(config.s2_margin_weight),
        s2_align_target=float(config.s2_align_target),
        s2_align_ceiling=float(config.s2_align_ceiling),
        s2_band_weight=float(config.s2_band_weight),
        device=device
    )
    best_val_text = f"{best_val_loss:.4f}" if saved_any else "N/A"
    print(
        f"[Stage2][Fold{fold_num}] final best checkpoint: {best_ckpt} | "
        f"BestValLoss {best_val_text} | "
        f"TestLossSimOnly {best_test_stats['loss_sim_only']:.4f} | "
        f"TestSimN(m/min/max/std) {best_test_stats['sim_normal']:.4f}/{best_test_stats['sim_normal_min']:.4f}/"
        f"{best_test_stats['sim_normal_max']:.4f}/{best_test_stats['sim_normal_std']:.4f} | "
        f"TestSimA(m/min/max/std) {best_test_stats['sim_abnormal']:.4f}/{best_test_stats['sim_abnormal_min']:.4f}/"
        f"{best_test_stats['sim_abnormal_max']:.4f}/{best_test_stats['sim_abnormal_std']:.4f} | "
        f"TestGap(m/min/max/std) {best_test_stats['sim_gap']:.4f}/{best_test_stats['sim_gap_min']:.4f}/"
        f"{best_test_stats['sim_gap_max']:.4f}/{best_test_stats['sim_gap_std']:.4f} | "
        f"TestBelow/Above {best_test_stats['ratio_below_target']:.2%}/{best_test_stats['ratio_above_ceiling']:.2%} | "
        f"TestImgStd {best_test_stats['img_std']:.4f}"
    )

    writer.close()
    del model
    torch.cuda.empty_cache()
    return best_test_stats


if __name__ == "__main__":
    parser = OptionParser()
    parser.add_option("--gpu", dest="gpu", default="9", type="str")
    parser.add_option("--seed", dest="seed", default=29, type="int")
    parser.add_option("--deterministic_strict", dest="deterministic_strict", default=1, type="int")
    parser.add_option("--dataset", dest="dataset", default="bddataset", type="str")
    parser.add_option("--diagnosis_task", dest="diagnosis_task", default="auto", type="str")
    parser.add_option("--dataset_prefix", dest="dataset_prefix", default="", type="str")
    parser.add_option("--data-path", dest="data_path", default="/path/to/private_dataset/", type="str")
    parser.add_option("--cp_path", dest="cp_path", default="./checkpoint/", type="str")
    parser.add_option("--unique_name", dest="unique_name", default="NLAE_Stage2", type="str")
    parser.add_option("--prev_unique_name", dest="prev_unique_name", default="NLAE_Stage1", type="str")
    parser.add_option("--emb_path", dest="emb_path", default="./qwen3_brain_embeddings.pt", type="str")
    parser.add_option("--init_ckpt", dest="init_ckpt", default="", type="str")
    parser.add_option("--batch_size", dest="batch_size", default=16, type="int")
    parser.add_option("--lr", dest="lr", default=0.0001, type="float")
    parser.add_option("--warmup_epoch", dest="warmup_epoch", default=5, type="int")
    parser.add_option("--max_epoch_s2", dest="max_epoch_s2", default=100, type="int")
    parser.add_option("--min_epoch_s2", dest="min_epoch_s2", default=10, type="int")
    parser.add_option("--patience_s2", dest="patience_s2", default=10, type="int")
    parser.add_option("--s2_earlystop_min_delta", dest="s2_earlystop_min_delta", default=4e-4, type="float")
    parser.add_option("--lr_min_ratio", dest="lr_min_ratio", default=0.1, type="float")
    parser.add_option("--max_grad_norm", dest="max_grad_norm", default=3.0, type="float")
    parser.add_option("--s2_use_grad_clip", dest="s2_use_grad_clip", default=0, type="int")
    parser.add_option("--s2_log_grad_norm", dest="s2_log_grad_norm", default=1, type="int")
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
    parser.add_option("--s2_node_lr_scale", dest="s2_node_lr_scale", default=0.10, type="float") #22
    parser.add_option("--s2_align_lr_scale", dest="s2_align_lr_scale", default=1.0, type="float") #22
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
        "stage2",
        config=config,
        log_dir=config.log_dir,
        log_file=config.log_file,
        level=config.log_level,
        capture_stdio=bool(int(config.log_capture_stdio)),
    )
    config.log_path = log_path
    log_run_info(logger, config)

    if float(config.s2_stop_min_sim_normal) > float(config.s2_stop_max_sim_normal):
        t = float(config.s2_stop_min_sim_normal)
        config.s2_stop_min_sim_normal = float(config.s2_stop_max_sim_normal)
        config.s2_stop_max_sim_normal = t
    config.base_unique_name = config.unique_name
    config.dataloader_worker_init_fn = default_worker_init_fn()
    configure_reproducibility(config.seed, deterministic_strict=bool(int(config.deterministic_strict)))

    fold_start = int(max(0, config.fold_start))
    fold_end = min(5, fold_start + int(max(1, config.num_folds)))
    for fold in range(fold_start, fold_end):
        stats = run_stage2_for_fold(config, fold)
        print(f"[Stage2][Fold{fold}] Test stats: {stats}")
