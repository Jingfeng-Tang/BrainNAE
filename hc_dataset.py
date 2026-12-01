import os

import numpy as np
import torch
from torch.utils.data import Dataset

from bd_dataset import (
    _VALID_MODES,
    _build_split_indices_from_labels,
    _get_split_cfg,
    _get_split_stratify_values,
    _infer_data_shape,
    _load_dataset_arrays,
    resolve_case_group,
    resolve_dataset_prefix,
)


class HCDataset(Dataset):
    """
    HC-only dataset for Stage 2 semantic alignment.
    Split is aligned with the case-control dataset global split:
    - Outer CV: test = 1 fold, train_pool = remaining 4 folds
    - Inner split from train_pool: val = 20%, train = 80%
    Then filter each split to HC only (label == 0).
    """

    def __init__(self, data_path, mode="train", transforms=None, flag=0, debug=False, config=None):
        if mode not in _VALID_MODES:
            raise ValueError(f"mode must be one of {_VALID_MODES}, got: {mode}")
        self.mode = mode
        self.transforms = transforms
        self.flag = int(flag)

        if debug:
            data_path = os.path.join(data_path, "debug")

        self.case_group = resolve_case_group(config)
        self.dataset_prefix = resolve_dataset_prefix(config)
        data_all, label_all, metadata = _load_dataset_arrays(data_path, config=config)

        split_seed, num_folds, val_ratio = _get_split_cfg(config)
        if self.flag < 0 or self.flag >= num_folds:
            raise ValueError(f"fold flag out of range: got {self.flag}, expected [0, {num_folds - 1}]")

        hc_indices = np.where(label_all == 0)[0].astype(np.int64)
        total_hc = int(hc_indices.shape[0])
        if total_hc < num_folds:
            raise ValueError(
                f"HC samples ({total_hc}) are fewer than num_folds ({num_folds}); "
                f"cannot run strict 5-fold split."
            )

        # Reuse the same splitting rule as BDDataset, then keep only HC.
        stratify_values, stratify_name = _get_split_stratify_values(label_all, metadata=metadata, config=config)
        global_splits = _build_split_indices_from_labels(
            labels=label_all,
            fold_id=self.flag,
            split_seed=split_seed,
            num_folds=num_folds,
            val_ratio=val_ratio,
            stratify_labels=stratify_values,
        )

        split_indices = {
            split_name: idx[(label_all[idx] == 0)].astype(np.int64) if idx.size > 0 else idx
            for split_name, idx in global_splits.items()
        }

        indices = split_indices[self.mode]
        if indices.size > 0 and np.any(label_all[indices] != 0):
            raise RuntimeError("Non-HC samples detected in HCDataset split.")

        train_set = set(split_indices["train"].tolist())
        val_set = set(split_indices["val"].tolist())
        test_set = set(split_indices["test"].tolist())
        if train_set & val_set or train_set & test_set or val_set & test_set:
            raise RuntimeError("Data leakage detected in HC split.")

        union_set = train_set | val_set | test_set
        if union_set != set(hc_indices.tolist()):
            raise RuntimeError(
                f"HC split does not cover all HC samples. Covered={len(union_set)}, total={len(hc_indices)}."
            )

        self.indices = indices.astype(np.int64)
        self.data_all = data_all
        self.total_hc = total_hc

        self.num_channels, self.num_nodes = _infer_data_shape(data_all)

        print(
            f"[HCDataset:{self.dataset_prefix}] Mode: {self.mode} | Fold: {self.flag} | "
            f"Samples: {self.indices.shape[0]} (Total HC pool: {self.total_hc}) | "
            f"split_by={stratify_name} | split_seed={split_seed} | val_ratio={val_ratio:.2f}"
        )

    def __len__(self):
        return self.indices.shape[0]

    def __getitem__(self, idx):
        real_idx = int(self.indices[idx])
        data = self.data_all[real_idx].copy()

        data[np.isnan(data)] = 0.0
        data[np.isinf(data)] = 1.0

        if self.transforms is not None:
            data = self.transforms(data)

        if data.ndim == 2:
            data = np.expand_dims(data, axis=0)

        data_tensor = torch.from_numpy(data.astype(np.float32))
        label_tensor = torch.tensor(0, dtype=torch.long)
        return data_tensor, label_tensor
