import glob
import os

import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from torch.utils.data import Dataset


_VALID_MODES = {"train", "val", "test"}
_NUM_FOLDS = 5
_SUPPORTED_CASE_GROUPS = {"BD", "MDD"}
_REST_META_MDD_DATASETS = {
    "rest-meta-mdd",
    "rest_meta_mdd",
    "rest-meta-mdd-aal",
    "rest_meta_mdd_aal",
    "rest-meta-mdd-aal-multisite",
    "rest_meta_mdd_aal_multisite",
}
_DIRECT2_AAL_DATASETS = {
    "direct2",
    "direct2-aal",
    "direct2_aal",
    "direct2-aal-single-site",
    "direct2_aal_single_site",
    "direct2-aal-two-site",
    "direct2_aal_two_site",
    "direct2-aal-multisite",
    "direct2_aal_multisite",
}
_MDD_AAL_NPZ_DATASETS = _REST_META_MDD_DATASETS | _DIRECT2_AAL_DATASETS


def _cfg_value(config, keys, default, cast):
    if config is None:
        return default
    for key in keys:
        if hasattr(config, key):
            return cast(getattr(config, key))
    return default


def _dataset_name(config=None):
    if config is None or not hasattr(config, "dataset"):
        return ""
    return str(getattr(config, "dataset")).strip().lower()


def is_rest_meta_mdd_config(config=None):
    return _dataset_name(config) in _REST_META_MDD_DATASETS


def is_direct2_aal_config(config=None):
    return _dataset_name(config) in _DIRECT2_AAL_DATASETS


def is_mdd_aal_npz_config(config=None):
    return _dataset_name(config) in _MDD_AAL_NPZ_DATASETS


def resolve_case_group(config=None):
    if is_mdd_aal_npz_config(config):
        raw = "MDD"
    else:
        raw = None
        if config is not None:
            for key in ("case_group", "diagnosis_task", "diagnosis"):
                if hasattr(config, key):
                    value = str(getattr(config, key)).strip()
                    if value and value.lower() != "auto":
                        raw = value
                        break
            if raw is None and hasattr(config, "dataset_prefix"):
                prefix = str(getattr(config, "dataset_prefix")).strip().upper()
                if prefix.startswith("MDD"):
                    raw = "MDD"
                elif prefix.startswith("BD"):
                    raw = "BD"
        if raw is None:
            raw = "BD"

    case_group = str(raw).strip().upper().replace("-", "_")
    if case_group in ("BD_HC", "BDHC"):
        case_group = "BD"
    elif case_group in ("MDD_HC", "MDDHC"):
        case_group = "MDD"
    if case_group not in _SUPPORTED_CASE_GROUPS:
        raise ValueError(
            f"Unsupported diagnosis_task/case_group: {raw}. "
            f"Expected one of: {sorted(_SUPPORTED_CASE_GROUPS)}."
        )
    return case_group


def resolve_dataset_prefix(config=None):
    prefix = _cfg_value(config, ("dataset_prefix",), "", str).strip()
    if prefix:
        return prefix
    if is_direct2_aal_config(config):
        return "DIRECT2_AAL116"
    if is_rest_meta_mdd_config(config):
        return "REST_META_MDD_AAL"
    return f"{resolve_case_group(config)}_HC"


def resolve_mapping_groups(config=None):
    groups_str = _cfg_value(config, ("mapping_groups",), "auto", str).strip()
    if groups_str == "" or groups_str.lower() == "auto":
        return f"HC,{resolve_case_group(config)}"
    return groups_str


def normalize_dataset_config(config):
    if config is None:
        return config
    config.case_group = resolve_case_group(config)
    if is_mdd_aal_npz_config(config):
        config.case_group = "MDD"
    config.diagnosis_task = config.case_group
    config.dataset_prefix = resolve_dataset_prefix(config)
    prefix_upper = str(config.dataset_prefix).strip().upper()
    if prefix_upper.startswith("BD") and config.case_group != "BD":
        raise ValueError(f"dataset_prefix={config.dataset_prefix} conflicts with diagnosis_task={config.case_group}.")
    if prefix_upper.startswith("MDD") and config.case_group != "MDD":
        raise ValueError(f"dataset_prefix={config.dataset_prefix} conflicts with diagnosis_task={config.case_group}.")
    if hasattr(config, "mapping_groups"):
        config.mapping_groups = resolve_mapping_groups(config)
    if config.case_group != "BD" and getattr(config, "dataset", "") == "bddataset":
        config.dataset = f"{config.case_group.lower()}dataset"
    return config


def _labels_to_binary(labels):
    labels = np.asarray(labels)
    if labels.ndim == 2:
        if labels.shape[1] != 2:
            raise ValueError(f"Expected one-hot labels with shape (N,2), got: {labels.shape}")
        labels = np.argmax(labels, axis=1)
    elif labels.ndim != 1:
        raise ValueError(f"Expected labels with shape (N,) or (N,2), got: {labels.shape}")
    return labels.astype(np.int64)


def _zero_diagonal(fc):
    if fc.ndim == 3 and fc.shape[-1] == fc.shape[-2]:
        idx = np.arange(fc.shape[-1])
        fc[:, idx, idx] = 0.0
    return fc


def _site_from_rest_id(sub_id):
    text = str(sub_id).strip()
    first = text.split("-")[0].split("_")[0]
    if first:
        return first
    return text


def _resolve_mdd_aal_npz_path(data_path, config=None):
    raw_path = os.path.abspath(os.path.expanduser(str(data_path)))
    if os.path.isfile(raw_path):
        return raw_path
    if not os.path.isdir(raw_path):
        raise FileNotFoundError(
            f"MDD AAL116 NPZ path not found: {raw_path}. "
            "Pass --data-path as the .npz file or as a directory containing the .npz."
        )

    dataset_name = _dataset_name(config)
    if is_direct2_aal_config(config):
        if "two-site" in dataset_name or "two_site" in dataset_name:
            exact_names = [
                "direct2_aal116_two-site_T140.npz",
                "direct2_aal116_two_site_T140.npz",
            ]
            patterns = [
                "direct2_aal116_two-site_T*.npz",
                "direct2_aal116_two_site_T*.npz",
            ]
        elif "single-site" in dataset_name or "single_site" in dataset_name:
            exact_names = [
                "direct2_aal116_single-site_T140.npz",
                "direct2_aal116_single_site_T140.npz",
            ]
            patterns = [
                "direct2_aal116_single-site_T*.npz",
                "direct2_aal116_single_site_T*.npz",
            ]
        elif "multisite" in dataset_name:
            exact_names = ["direct2_aal116_T140.npz"]
            patterns = ["direct2_aal116_T*.npz"]
        else:
            exact_names = [
                "direct2_aal116_single-site_T140.npz",
                "direct2_aal116_single_site_T140.npz",
                "direct2_aal116_T140.npz",
            ]
            patterns = [
                "direct2_aal116_single-site_T*.npz",
                "direct2_aal116_single_site_T*.npz",
                "direct2_aal116_T*.npz",
            ]
    elif "multisite" in dataset_name:
        patterns = [
            "rest-meta-mdd_aal_multisite_T*.npz",
            "rest_meta_mdd_aal_multisite_T*.npz",
        ]
        exact_names = []
    elif dataset_name in {"rest-meta-mdd-aal", "rest_meta_mdd_aal"}:
        exact_names = [
            "rest-meta-mdd_aal_s20.npz",
            "rest_meta_mdd_aal_s20.npz",
        ]
        patterns = []
    else:
        exact_names = [
            "rest-meta-mdd_aal_multisite_T140.npz",
            "rest_meta_mdd_aal_multisite_T140.npz",
            "rest-meta-mdd_aal_s20.npz",
            "rest_meta_mdd_aal_s20.npz",
        ]
        patterns = [
            "rest-meta-mdd_aal_multisite_T*.npz",
            "rest_meta_mdd_aal_multisite_T*.npz",
            "rest-meta-mdd_aal*.npz",
            "rest_meta_mdd_aal*.npz",
        ]

    for name in exact_names:
        candidate = os.path.join(raw_path, name)
        if os.path.isfile(candidate):
            return candidate

    matches = []
    for pattern in patterns:
        matches.extend(glob.glob(os.path.join(raw_path, pattern)))
    matches = sorted(set(os.path.abspath(x) for x in matches if os.path.isfile(x)))
    if matches:
        return matches[0]

    npz_files = sorted(glob.glob(os.path.join(raw_path, "*.npz")))
    if len(npz_files) == 1:
        return os.path.abspath(npz_files[0])

    raise FileNotFoundError(
        f"Cannot resolve an AAL116 NPZ for dataset={dataset_name!r} under: {raw_path}. "
        "Expected a REST-meta-MDD or DIRECT2 AAL116 .npz file."
    )


def _resolve_rest_meta_mdd_npz_path(data_path, config=None):
    """Backward-compatible alias for older callers."""
    return _resolve_mdd_aal_npz_path(data_path, config=config)


def _severity_from_hamd(labels, hamd):
    severity = np.full(labels.shape[0], -1, dtype=np.int64)
    known = np.zeros(labels.shape[0], dtype=bool)
    if hamd is None:
        return severity, known

    hamd = np.asarray(hamd, dtype=np.float32).reshape(-1)
    if hamd.shape[0] != labels.shape[0]:
        raise ValueError(f"HAMD size mismatch: {hamd.shape[0]} vs labels {labels.shape[0]}")

    case_mask = labels == 1
    valid = case_mask & np.isfinite(hamd)
    severity[valid & (hamd <= 16.0)] = 0
    severity[valid & (hamd > 16.0) & (hamd <= 23.0)] = 1
    severity[valid & (hamd > 23.0)] = 2
    known[valid] = True
    return severity, known


def _load_mdd_aal_npz(data_path, config=None):
    npz_path = _resolve_mdd_aal_npz_path(data_path, config=config)
    with np.load(npz_path, allow_pickle=True) as cache:
        keys = set(cache.files)
        if "aal_pcc" not in keys:
            raise KeyError(
                f"MDD AAL116 NPZ must contain 'aal_pcc'. Got keys={sorted(keys)}. "
                "Non-AAL116 files are not compatible with the current text concepts."
            )
        if "label" not in keys:
            raise KeyError(f"MDD AAL116 NPZ missing 'label'. keys={sorted(keys)}")

        data = np.asarray(cache["aal_pcc"], dtype=np.float32).copy()
        labels = _labels_to_binary(cache["label"])
        ids = np.asarray(cache["id"]).astype(str) if "id" in keys else np.arange(labels.shape[0]).astype(str)
        site = np.asarray(cache["site"]).astype(str) if "site" in keys else np.array([_site_from_rest_id(x) for x in ids])
        hamd = np.asarray(cache["hamd"], dtype=np.float32).copy() if "hamd" in keys else None

    if data.ndim != 3 or data.shape[1:] != (116, 116):
        raise ValueError(
            f"MDD AAL data must have shape (N,116,116), got: {data.shape}. "
            "The current NLAE concept embeddings are AAL116."
        )
    if data.shape[0] != labels.shape[0]:
        raise ValueError(f"Data/label size mismatch: data={data.shape[0]}, label={labels.shape[0]}")
    if ids.shape[0] != labels.shape[0] or site.shape[0] != labels.shape[0]:
        raise ValueError("MDD AAL NPZ id/site length must match labels.")

    data = np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    data = _zero_diagonal(data)
    severity, severity_known = _severity_from_hamd(labels, hamd)
    metadata = {
        "source_path": npz_path,
        "id": ids.tolist(),
        "site": site.astype(str),
        "hamd": hamd,
        "native_severity_id": severity,
        "native_severity_known": severity_known,
    }
    return data, labels, metadata


def _load_rest_meta_mdd_npz(data_path, config=None):
    """Backward-compatible alias for older callers."""
    return _load_mdd_aal_npz(data_path, config=config)


def _load_dataset_arrays(dataset_dir, config=None):
    if is_mdd_aal_npz_config(config):
        return _load_mdd_aal_npz(dataset_dir, config=config)

    dataset_prefix = resolve_dataset_prefix(config)
    data_file = os.path.join(dataset_dir, f"{dataset_prefix}.npy")
    label_file = os.path.join(dataset_dir, f"{dataset_prefix}_label.npy")
    try:
        data = np.load(data_file, mmap_mode="r", allow_pickle=False)
        labels = np.load(label_file, mmap_mode="r", allow_pickle=False)
    except FileNotFoundError as err:
        raise FileNotFoundError(
            f"Cannot find dataset files under: {dataset_dir}. "
            f"Expected {dataset_prefix}.npy and {dataset_prefix}_label.npy."
        ) from err

    if data.shape[0] != labels.shape[0]:
        raise ValueError(
            f"Data/label size mismatch: data has {data.shape[0]} samples, "
            f"label has {labels.shape[0]} samples."
        )
    return data, labels, {}


def _load_data_and_labels(dataset_dir, config=None):
    data, labels, _ = _load_dataset_arrays(dataset_dir, config=config)
    return data, labels


def _load_dataset_standard_ids(config, expected_size):
    if config is None:
        return None
    enable = _cfg_value(config, ("use_dataset_standard_ids",), 0, int)
    if int(enable) != 1:
        return None

    mapping_xlsx = _cfg_value(config, ("mapping_xlsx",), "./Nanjing-sheet(final).xlsx", str)
    mapping_sheet = _cfg_value(config, ("mapping_sheet",), "final", str)
    groups_str = resolve_mapping_groups(config)
    keep_groups = {str(x).strip().upper() for x in str(groups_str).split(",") if str(x).strip() != ""}
    if not keep_groups:
        raise ValueError("--mapping_groups cannot be empty when use_dataset_standard_ids=1.")

    mapping_xlsx = os.path.abspath(mapping_xlsx)

    if not os.path.isfile(mapping_xlsx):
        raise FileNotFoundError(f"Mapping xlsx not found: {mapping_xlsx}")

    # Lazy import so Stage1/2/4 remain usable even if analysis scripts are absent on server.
    try:
        from analyze_scale_match_coverage import find_column, normalize_standard_id, read_xlsx_sheet_rows
    except Exception as err:
        raise ImportError(
            "use_dataset_standard_ids=1 requires analyze_scale_match_coverage.py in PYTHONPATH."
        ) from err

    _, mapping_rows = read_xlsx_sheet_rows(mapping_xlsx, mapping_sheet)
    if not mapping_rows:
        raise ValueError(f"No rows in mapping sheet: {mapping_sheet}")

    cols = list(mapping_rows[0].keys())
    col_group = find_column(cols, ["group", "\u5206\u7ec4", "\u8bca\u65ad"])
    col_index = find_column(cols, ["index", "standard_id", "standardid", "\u7247\u6bb5id"])
    if col_group is None or col_index is None:
        raise ValueError(f"Cannot find group/index columns in mapping sheet. columns={cols}")

    out = []
    for r in mapping_rows:
        g = str(r.get(col_group, "")).strip().upper()
        if g not in keep_groups:
            continue
        sid = normalize_standard_id(r.get(col_index, ""))
        if sid:
            out.append(sid)

    if len(out) < int(expected_size):
        raise ValueError(
            f"Mapping standard_id count ({len(out)}) < dataset size ({int(expected_size)}). "
            f"Please check mapping_groups/mapping_sheet."
        )
    if len(out) > int(expected_size):
        out = out[: int(expected_size)]
    return out


def _infer_data_shape(data):
    if data.ndim == 3:
        return 1, int(data.shape[1])
    if data.ndim == 4:
        return int(data.shape[1]), int(data.shape[2])
    raise ValueError(f"Unsupported data shape: {data.shape}")


def _validate_split_sets(train_idx, val_idx, test_idx, total_size):
    train_set = set(train_idx.tolist())
    val_set = set(val_idx.tolist())
    test_set = set(test_idx.tolist())
    if train_set & val_set or train_set & test_set or val_set & test_set:
        raise RuntimeError("Data leakage detected: split overlap exists.")
    full_set = set(np.arange(total_size, dtype=np.int64).tolist())
    union_set = train_set | val_set | test_set
    if union_set != full_set:
        raise RuntimeError(
            f"Split does not cover all samples. Covered={len(union_set)}, total={len(full_set)}."
        )


def _get_split_cfg(config):
    split_seed = _cfg_value(config, ("split_seed", "seed"), 29, int)
    num_folds = _cfg_value(config, ("num_cv_folds",), _NUM_FOLDS, int)
    val_ratio = _cfg_value(config, ("val_ratio",), 0.2, float)
    if num_folds != _NUM_FOLDS:
        raise ValueError(f"This project enforces standard 5-fold CV, but num_cv_folds={num_folds}.")
    if not (0.0 < val_ratio < 1.0):
        raise ValueError(f"val_ratio must be in (0, 1), got: {val_ratio}")
    return split_seed, num_folds, val_ratio


def _get_split_stratify_values(labels, metadata=None, config=None):
    labels = np.asarray(labels, dtype=np.int64)
    if is_mdd_aal_npz_config(config) and metadata is not None and metadata.get("site") is not None:
        site = np.asarray(metadata["site"]).astype(str)
        unique_site_count = len(np.unique(site))
        dataset_name = _dataset_name(config)
        split_flag = _cfg_value(config, ("aal_npz_split_by_site", "rest_meta_split_by_site"), -1, int)
        generic_multisite_name = dataset_name in {
            "rest-meta-mdd",
            "rest_meta_mdd",
            "direct2",
            "direct2-aal",
            "direct2_aal",
        }
        split_by_site = (
            split_flag == 1
            or (
                split_flag != 0
                and ("multisite" in dataset_name or (generic_multisite_name and unique_site_count > 1))
            )
        )
        if split_by_site:
            return site, "site"
    return labels, "label"


def _build_split_indices_from_labels(labels, fold_id, split_seed=29, num_folds=5, val_ratio=0.2,
                                     stratify_labels=None):
    labels = np.asarray(labels, dtype=np.int64)
    if labels.ndim != 1:
        raise ValueError(f"labels must be 1-D, got shape: {labels.shape}")
    split_labels = labels if stratify_labels is None else np.asarray(stratify_labels)
    if split_labels.ndim != 1 or split_labels.shape[0] != labels.shape[0]:
        raise ValueError(
            f"stratify_labels must be 1-D with length {labels.shape[0]}, got shape: {split_labels.shape}"
        )
    if fold_id < 0 or fold_id >= num_folds:
        raise ValueError(f"fold flag out of range: got {fold_id}, expected [0, {num_folds - 1}]")
    classes, class_counts = np.unique(split_labels, return_counts=True)
    if int(np.min(class_counts)) < num_folds:
        raise ValueError(
            f"Each class must have at least {num_folds} samples for stratified {num_folds}-fold split. "
            f"Got class counts: {dict(zip(classes.tolist(), class_counts.tolist()))}"
        )

    # Outer CV: 1 fold test, 4 folds train_pool (stratified).
    x_dummy = np.zeros(labels.shape[0], dtype=np.int8)
    skf = StratifiedKFold(n_splits=num_folds, shuffle=True, random_state=int(split_seed))
    outer_splits = list(skf.split(x_dummy, split_labels))
    train_pool_idx, test_idx = outer_splits[fold_id]
    train_pool_idx = train_pool_idx.astype(np.int64)
    test_idx = test_idx.astype(np.int64)

    # Inner split from train_pool: val_ratio for val, remainder for train (stratified).
    pool_labels = split_labels[train_pool_idx]
    try:
        sss = StratifiedShuffleSplit(
            n_splits=1,
            test_size=float(val_ratio),
            random_state=int(split_seed) + int(fold_id) + 1000,
        )
        rel_train_idx, rel_val_idx = next(sss.split(np.zeros(train_pool_idx.shape[0], dtype=np.int8), pool_labels))
    except ValueError as err:
        raise ValueError(
            "Unable to create stratified train/val split from training pool. "
            f"fold={fold_id}, val_ratio={val_ratio}, pool_class_counts="
            f"{dict(zip(*np.unique(pool_labels, return_counts=True)))}"
        ) from err

    train_idx = train_pool_idx[rel_train_idx].astype(np.int64)
    val_idx = train_pool_idx[rel_val_idx].astype(np.int64)

    # Optional deterministic shuffle within each split.
    rng = np.random.default_rng(int(split_seed) + int(fold_id) * 10000 + 7)
    if train_idx.size > 0:
        train_idx = rng.permutation(train_idx).astype(np.int64)
    if val_idx.size > 0:
        val_idx = rng.permutation(val_idx).astype(np.int64)
    if test_idx.size > 0:
        test_idx = rng.permutation(test_idx).astype(np.int64)

    _validate_split_sets(train_idx, val_idx, test_idx, total_size=labels.shape[0])
    return {"train": train_idx, "val": val_idx, "test": test_idx}


class BDDataset(Dataset):
    """
    Case-control dataset (BD/HC by default, optionally MDD/HC) with strict stratified standard 5-fold split:
    - Outer CV: test = 1 fold, train_pool = remaining 4 folds
    - Inner split from train_pool: val = 20%, train = 80% (stratified by class)
    """

    def __init__(
        self,
        data_path,
        mode="train",
        transforms=None,
        flag=0,
        debug=False,
        config=None,
        return_concept_label=False,
    ):
        if mode not in _VALID_MODES:
            raise ValueError(f"mode must be one of {_VALID_MODES}, got: {mode}")
        self.mode = mode

        if debug:
            data_path = os.path.join(data_path, "debug")

        self.dataset_dir = data_path
        self.transforms = transforms
        self.flag = int(flag)
        self.args = config
        self.return_concept_label = return_concept_label
        self.return_index = bool(_cfg_value(config, ("return_index",), 0, int))
        self.return_standard_id = bool(_cfg_value(config, ("return_standard_id",), 0, int))
        self.case_group = resolve_case_group(config)
        self.dataset_prefix = resolve_dataset_prefix(config)

        data, label, metadata = _load_dataset_arrays(self.dataset_dir, config=config)
        self.dataset_metadata = metadata

        split_seed, num_folds, val_ratio = _get_split_cfg(config)
        if self.flag < 0 or self.flag >= num_folds:
            raise ValueError(f"fold flag out of range: got {self.flag}, expected [0, {num_folds - 1}]")

        unique_classes = np.unique(label).astype(np.int64)
        if not np.array_equal(unique_classes, np.array([0, 1], dtype=np.int64)):
            raise ValueError(f"Expected binary labels [0, 1], got: {unique_classes.tolist()}")

        self.dataList = data
        self.labelList = label
        if metadata.get("id") is not None:
            self.standard_ids = list(metadata["id"])
        else:
            self.standard_ids = _load_dataset_standard_ids(config, expected_size=label.shape[0])
        self.siteList = metadata.get("site")
        self.hamdList = metadata.get("hamd")
        if metadata.get("native_severity_id") is not None:
            self.native_severity_id_by_real_idx = torch.from_numpy(
                np.asarray(metadata["native_severity_id"], dtype=np.int64)
            )
            self.native_severity_known_by_real_idx = torch.from_numpy(
                np.asarray(metadata["native_severity_known"], dtype=bool)
            )

        self.num_channels, self.num_nodes = _infer_data_shape(data)

        stratify_values, stratify_name = _get_split_stratify_values(label, metadata=metadata, config=config)
        combined = _build_split_indices_from_labels(
            labels=label,
            fold_id=self.flag,
            split_seed=split_seed,
            num_folds=num_folds,
            val_ratio=val_ratio,
            stratify_labels=stratify_values,
        )
        self.index_list = combined[self.mode].astype(np.int64)

        # HC -> all normal, case group -> all abnormal trend (weak concept label).
        self.concept_label_map = [
            [0, 0, 0, 0, 0, 0],
            [1, 1, 1, 1, 1, 1],
        ]

        print(
            f"[{self.case_group}Dataset] Mode: {self.mode} | Fold: {self.flag} | "
            f"Samples: {self.index_list.shape[0]} | data={self.dataset_prefix} | "
            f"split_by={stratify_name} | split_seed={split_seed} | val_ratio={val_ratio:.2f}"
        )

    def __len__(self):
        return self.index_list.shape[0]

    def __getitem__(self, idx):
        real_idx = int(self.index_list[idx])
        data = self.dataList[real_idx].copy()
        label = int(self.labelList[real_idx])

        data[np.isnan(data)] = 0.0
        data[np.isinf(data)] = 1.0

        if self.transforms is not None:
            data = self.transforms(data)

        if data.ndim == 2:
            data = np.expand_dims(data, axis=0)

        data_tensor = torch.from_numpy(data.astype(np.float32))
        label_tensor = torch.tensor(label, dtype=torch.long)

        if self.return_concept_label:
            if label < 0 or label >= len(self.concept_label_map):
                raise ValueError(f"Unexpected label for concept mapping: {label}")
            concept_label_array = np.array(self.concept_label_map[label], dtype=np.float32)
            concept_label_tensor = torch.from_numpy(concept_label_array)
            base = (data_tensor, label_tensor, concept_label_tensor)
        else:
            base = (data_tensor, label_tensor)

        extras = []
        if self.return_index:
            extras.append(torch.tensor(real_idx, dtype=torch.long))
        if self.return_standard_id:
            sid = ""
            if self.standard_ids is not None and 0 <= real_idx < len(self.standard_ids):
                sid = self.standard_ids[real_idx]
            extras.append(sid)

        if not extras:
            return base
        return (*base, *extras)
