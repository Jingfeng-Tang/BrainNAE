import argparse
import os
import re
import sys
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
import scipy.io as sio
from tqdm import tqdm


FISHER_Z_CLIP_EPS = 1e-7
DEFAULT_MAT_DIR = "/path/to/DIRECT2/ROISignals_SurfLHSurfRHVolu_FunSurfWCF"
DEFAULT_NC_XLSX = "/path/to/DIRECT2/NC.xlsx"
DEFAULT_MDD_XLSX = "/path/to/DIRECT2/MDD.xlsx"
DEFAULT_OUTPUT = "/path/to/DIRECT2/direct2_aal116_T140.npz"
DEFAULT_ROI_START = 0
DEFAULT_ROI_END = 116

HAMD17_BINS = [
    (0, 7, "No depression  (0-7)"),
    (8, 16, "Mild           (8-16)"),
    (17, 23, "Moderate       (17-23)"),
    (24, 10 ** 9, "Severe         (>=24)"),
]


class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, s):
        for stream in self.streams:
            stream.write(s)
        return len(s)

    def flush(self):
        for stream in self.streams:
            stream.flush()


def normalize_id(value):
    if value is None or pd.isna(value):
        return ""
    sub_id = str(value).strip()
    sub_id = re.sub(r"\.0$", "", sub_id)
    sub_id = re.sub(r"^ROISignals_", "", sub_id)
    sub_id = re.sub(r"\.mat$", "", sub_id, flags=re.IGNORECASE)
    return sub_id.strip()


def parse_site_from_id(sub_id):
    parts = re.split(r"[-_]", str(sub_id).strip())
    return parts[0] if parts and parts[0] else "Unknown"


def site_sort_key(site):
    text = str(site)
    match = re.match(r"^([A-Za-z]+)(\d+)$", text)
    if match:
        return match.group(1), int(match.group(2))
    return text, -1


def find_column(df, candidates, required=True):
    columns = list(df.columns)
    lowered = {str(col).strip().lower(): col for col in columns}
    for name in candidates:
        key = name.strip().lower()
        if key in lowered:
            return lowered[key]
    if required:
        raise KeyError(f"missing required column; candidates={candidates}, columns={columns}")
    return None


def norm_sex(value):
    if value is None or pd.isna(value):
        return "NaN"
    text = str(value).strip().lower()
    if text in ("1", "m", "male", "\u7537"):
        return "M"
    if text in ("2", "f", "female", "\u5973"):
        return "F"
    try:
        number = int(float(text))
        if number == 1:
            return "M"
        if number == 2:
            return "F"
    except (TypeError, ValueError):
        pass
    return str(value).strip()


def get_float(row, col):
    if col is None:
        return None
    value = row.get(col)
    if value is None or pd.isna(value):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def hamd_band(value):
    for lo, hi, label in HAMD17_BINS:
        if lo <= value <= hi:
            return label
    return "Unknown"


def summarize_demo(rows, with_hamd=False):
    lines = [f"n={len(rows)}"]
    sex_norm = Counter(norm_sex(row["sex"]) for row in rows)
    sex_raw = Counter("NaN" if row["sex"] is None or pd.isna(row["sex"]) else str(row["sex"]) for row in rows)
    lines.append("Sex normalized: " + ", ".join(f"{k}={sex_norm[k]}" for k in sorted(sex_norm, key=str)))
    lines.append("Sex raw       : " + ", ".join(f"{k}:{sex_raw[k]}" for k in sorted(sex_raw, key=str)))

    ages = [row["age"] for row in rows if row["age"] is not None]
    if ages:
        arr = np.asarray(ages, dtype=np.float64)
        lines.append(
            f"Age           : n={len(arr)}, mean={arr.mean():.2f}, std={arr.std(ddof=0):.2f}, "
            f"median={np.median(arr):.1f}, range=[{arr.min():.1f}, {arr.max():.1f}]"
        )
    else:
        lines.append("Age           : no valid values")

    if with_hamd:
        hamds = [row["hamd"] for row in rows if row["hamd"] is not None]
        if hamds:
            arr = np.asarray(hamds, dtype=np.float64)
            lines.append(
                f"HAMDTotal17   : n={len(arr)}, mean={arr.mean():.2f}, std={arr.std(ddof=0):.2f}, "
                f"median={np.median(arr):.1f}, range=[{arr.min():.1f}, {arr.max():.1f}]"
            )
            band_count = Counter(hamd_band(value) for value in hamds)
            for _lo, _hi, label in HAMD17_BINS:
                count = band_count.get(label, 0)
                pct = 100.0 * count / len(hamds)
                lines.append(f"    {label:<22}: {count:4d} ({pct:5.1f}%)")
        else:
            lines.append("HAMDTotal17   : no valid values")

    return lines


def parse_sheet(value):
    if isinstance(value, int):
        return value
    text = str(value).strip()
    if re.fullmatch(r"\d+", text):
        return int(text)
    return text


def read_excel(path, sheet):
    print(f"Reading Excel: {path}")
    return pd.read_excel(path, sheet_name=sheet)


def build_mat_index(mat_dir):
    index = {}
    duplicates = Counter()
    for filename in os.listdir(mat_dir):
        if not filename.lower().endswith(".mat"):
            continue
        sub_id = normalize_id(filename)
        key = sub_id.lower()
        path = os.path.join(mat_dir, filename)
        if key in index:
            duplicates[key] += 1
            continue
        index[key] = path
    if duplicates:
        print(f"Warning: duplicate mat IDs ignored: {dict(duplicates)}")
    print(f"Indexed mat files: {len(index)}")
    return index


def find_mat_path(sub_id, mat_dir, mat_index):
    direct = os.path.join(mat_dir, f"ROISignals_{sub_id}.mat")
    if os.path.exists(direct):
        return direct
    direct = os.path.join(mat_dir, f"{sub_id}.mat")
    if os.path.exists(direct):
        return direct
    return mat_index.get(str(sub_id).lower())


def load_roi_signal(mat_path):
    md = sio.loadmat(mat_path)
    candidates = []
    for key, value in md.items():
        if key.startswith("__"):
            continue
        arr = np.asarray(value)
        if arr.ndim != 2 or not np.issubdtype(arr.dtype, np.number):
            continue
        candidates.append((key, arr))

    if not candidates:
        raise ValueError("no 2D numeric ROI signal found")

    preferred_names = {"roisignals", "roi_signals", "signals", "signal"}
    for key, arr in candidates:
        if key.lower() in preferred_names:
            return key, np.asarray(arr, dtype=np.float64)

    key, arr = max(candidates, key=lambda item: item[1].size)
    return key, np.asarray(arr, dtype=np.float64)


def middle_window(signal, t_target):
    if t_target <= 0:
        return signal
    start = (signal.shape[0] - t_target) // 2
    return signal[start:start + t_target, :]


def fisher_z_transform_fc(pcc):
    pcc = np.asarray(pcc, dtype=np.float64)
    pcc = np.nan_to_num(pcc, nan=0.0, posinf=0.0, neginf=0.0)
    pcc = np.clip(pcc, -1.0 + FISHER_Z_CLIP_EPS, 1.0 - FISHER_Z_CLIP_EPS)
    z = np.arctanh(pcc)
    z = np.nan_to_num(z, nan=0.0, posinf=0.0, neginf=0.0)
    np.fill_diagonal(z, 0.0)
    return z


def get_hamd(row, hamd_col):
    return get_float(row, hamd_col)


def make_records(nc_df, mdd_df, nc_id_col, mdd_id_col):
    records = []
    for _, row in nc_df.iterrows():
        sub_id = normalize_id(row[nc_id_col])
        if sub_id:
            records.append({"id": sub_id, "group": "NC", "label": 0, "row": row})
    for _, row in mdd_df.iterrows():
        sub_id = normalize_id(row[mdd_id_col])
        if sub_id:
            records.append({"id": sub_id, "group": "MDD", "label": 1, "row": row})
    return records


def scan_site_t(records, mat_dir, mat_index):
    site_t = defaultdict(Counter)
    site_no_mat = Counter()
    site_err = Counter()
    signal_keys = Counter()

    for rec in tqdm(records, desc="Pass1-scan"):
        sub_id = rec["id"]
        site = parse_site_from_id(sub_id)
        mat_path = find_mat_path(sub_id, mat_dir, mat_index)
        if mat_path is None:
            site_no_mat[site] += 1
            continue
        try:
            sig_key, signal = load_roi_signal(mat_path)
            signal_keys[sig_key] += 1
            site_t[site][int(signal.shape[0])] += 1
        except Exception as exc:
            site_err[site] += 1
            print(f"Pass1 mat_err {sub_id}: {exc}")

    return site_t, site_no_mat, site_err, signal_keys


def decide_eligible_sites(site_t, site_no_mat, site_err, t_target, enable_site_filter):
    all_sites = sorted(set(site_t) | set(site_no_mat) | set(site_err), key=site_sort_key)
    eligible = set()
    dropped = {}

    print("\nSite T distribution")
    print(f"{'site':<12}{'n_ok':>6}{'no_mat':>8}{'err':>6}  {'T->count':<36}decision")
    for site in all_sites:
        counts = site_t[site]
        n_ok = sum(counts.values())
        t_text = ", ".join(f"{t}:{counts[t]}" for t in sorted(counts)) if counts else "-"
        if n_ok == 0:
            dropped[site] = "no successful mat loads"
            decision = "DROP"
        elif enable_site_filter and t_target > 0 and min(counts) < t_target:
            dropped[site] = f"min T={min(counts)} < {t_target}"
            decision = f"DROP ({dropped[site]})"
        else:
            eligible.add(site)
            decision = "KEEP"
        print(f"{site:<12}{n_ok:>6}{site_no_mat[site]:>8}{site_err[site]:>6}  {t_text:<36}{decision}")

    print(f"\nEligible sites: {sorted(eligible, key=site_sort_key)}")
    print(f"Dropped sites : {dict(sorted(dropped.items(), key=lambda item: site_sort_key(item[0])))}")
    return eligible, dropped


def restrict_to_largest_site(data, stats, by_site, by_t, demo_rows, excluded):
    """Keep the site with the most samples after all sample-level filters."""
    site_counts = Counter(data["site"])
    if not site_counts:
        raise RuntimeError("No valid samples remain; cannot select a single site.")

    ranked_sites = sorted(site_counts, key=lambda site: (-site_counts[site], site_sort_key(site)))
    selected_site = ranked_sites[0]
    selected_count = site_counts[selected_site]

    print("\nSingle-site selection (after all filters)")
    print(f"{'site':<12}{'valid_n':>10}{'decision':>12}")
    for site in ranked_sites:
        decision = "KEEP" if site == selected_site else "DROP"
        print(f"{site:<12}{site_counts[site]:>10}{decision:>12}")
    print(f"Selected site: {selected_site} (n={selected_count})")

    keep_indices = []
    for idx, site in enumerate(data["site"]):
        if site == selected_site:
            keep_indices.append(idx)
            continue

        label = np.asarray(data["label"][idx])
        group = "NC" if int(np.argmax(label)) == 0 else "MDD"
        excluded.append({
            "id": data["id"][idx],
            "group": group,
            "site": site,
            "T": int(data["T_orig"][idx]),
            "reason": "single_site_filter",
            "detail": f"kept_site={selected_site}; kept_site_n={selected_count}",
        })
        stats[group]["single_site_filter"] += 1
        stats[group]["pass"] -= 1

    for key, values in data.items():
        data[key] = [values[idx] for idx in keep_indices]

    for group in ("NC", "MDD"):
        demo_rows[group][:] = [row for row in demo_rows[group] if row["site"] == selected_site]
        by_site[group].clear()
        by_t[group].clear()

    for label, site, t_full in zip(data["label"], data["site"], data["T_orig"]):
        group = "NC" if int(np.argmax(np.asarray(label))) == 0 else "MDD"
        by_site[group][site] += 1
        by_t[group][int(t_full)] += 1

    return selected_site


def restrict_to_ranked_sites(data, stats, by_site, by_t, demo_rows, excluded, ranks,
                             reason="multi_site_filter"):
    """Keep only the sites at the given 0-based size ranks (after all sample-level filters).

    ranks: iterable of 0-based ranks into the descending per-site sample-count ordering,
    e.g. (1, 2) keeps the 2nd and 3rd largest sites. The ranking tie-break matches
    restrict_to_largest_site (more samples first, then site_sort_key).
    """
    site_counts = Counter(data["site"])
    if not site_counts:
        raise RuntimeError("No valid samples remain; cannot select sites.")

    ranked_sites = sorted(site_counts, key=lambda site: (-site_counts[site], site_sort_key(site)))
    wanted_ranks = sorted({int(r) for r in ranks})
    available = [(site, site_counts[site]) for site in ranked_sites]
    if any(r < 0 or r >= len(ranked_sites) for r in wanted_ranks):
        raise RuntimeError(
            f"Requested 0-based ranks {wanted_ranks} but only {len(ranked_sites)} site(s) "
            f"available: {available}"
        )
    selected_sites = [ranked_sites[r] for r in wanted_ranks]
    selected_set = set(selected_sites)
    selected_detail = "; ".join(f"{site}(n={site_counts[site]})" for site in selected_sites)

    print("\nMulti-site selection (after all filters)")
    print(f"{'rank':<6}{'site':<12}{'valid_n':>10}{'decision':>12}")
    for rank, site in enumerate(ranked_sites):
        decision = "KEEP" if site in selected_set else "DROP"
        print(f"{rank:<6}{site:<12}{site_counts[site]:>10}{decision:>12}")
    total = sum(site_counts[site] for site in selected_sites)
    print(f"Selected sites: {selected_sites} (ranks={wanted_ranks}, total n={total})")

    keep_indices = []
    for idx, site in enumerate(data["site"]):
        if site in selected_set:
            keep_indices.append(idx)
            continue

        label = np.asarray(data["label"][idx])
        group = "NC" if int(np.argmax(label)) == 0 else "MDD"
        excluded.append({
            "id": data["id"][idx],
            "group": group,
            "site": site,
            "T": int(data["T_orig"][idx]),
            "reason": reason,
            "detail": f"kept_sites={selected_detail}",
        })
        stats[group][reason] += 1
        stats[group]["pass"] -= 1

    for key, values in data.items():
        data[key] = [values[idx] for idx in keep_indices]

    for group in ("NC", "MDD"):
        demo_rows[group][:] = [row for row in demo_rows[group] if row["site"] in selected_set]
        by_site[group].clear()
        by_t[group].clear()

    for label, site, t_full in zip(data["label"], data["site"], data["T_orig"]):
        group = "NC" if int(np.argmax(np.asarray(label))) == 0 else "MDD"
        by_site[group][site] += 1
        by_t[group][int(t_full)] += 1

    return selected_sites


def process_direct2(args):
    nc_df = read_excel(args.nc_xlsx, args.nc_sheet)
    mdd_df = read_excel(args.mdd_xlsx, args.mdd_sheet)

    nc_id_col = find_column(nc_df, ["ID"])
    mdd_id_col = find_column(mdd_df, ["ID"])
    hamd_col = find_column(mdd_df, ["HAMDTotal17", "HAMD", "HDRS", "HAMD17"])
    nc_sex_col = find_column(nc_df, ["Sex", "Gender"], required=False)
    mdd_sex_col = find_column(mdd_df, ["Sex", "Gender"], required=False)
    nc_age_col = find_column(nc_df, ["Age"], required=False)
    mdd_age_col = find_column(mdd_df, ["Age"], required=False)
    print(f"NC ID column : {nc_id_col}")
    print(f"MDD ID column: {mdd_id_col}")
    print(f"HAMD column  : {hamd_col}")
    print(f"NC Sex/Age   : {nc_sex_col} / {nc_age_col}")
    print(f"MDD Sex/Age  : {mdd_sex_col} / {mdd_age_col}")
    print(f"T target     : {args.t_target} (0 means no crop)")
    print(f"ROI columns  : [{args.roi_start}, {args.roi_end if args.roi_end is not None else 'end'})")
    print(f"FC key       : {args.fc_key}")
    print(f"Site filter  : {not args.no_site_filter}")

    mat_index = build_mat_index(args.mat_dir)
    records = make_records(nc_df, mdd_df, nc_id_col, mdd_id_col)
    print(f"Excel records: total={len(records)} NC={sum(r['group'] == 'NC' for r in records)} MDD={sum(r['group'] == 'MDD' for r in records)}")

    site_t, site_no_mat, site_err, signal_keys = scan_site_t(records, args.mat_dir, mat_index)
    print(f"ROI signal keys seen in mat files: {dict(signal_keys)}")
    eligible_sites, dropped_sites = decide_eligible_sites(
        site_t=site_t,
        site_no_mat=site_no_mat,
        site_err=site_err,
        t_target=args.t_target,
        enable_site_filter=not args.no_site_filter,
    )

    data = {"id": [], "label": [], "site": [], "hamd": [], "T_orig": [], args.fc_key: []}
    stats = {
        "NC": Counter(),
        "MDD": Counter(),
    }
    by_site = {"NC": Counter(), "MDD": Counter()}
    by_t = {"NC": Counter(), "MDD": Counter()}
    excluded = []
    site_drop_skip = Counter()
    demo_rows = {"NC": [], "MDD": []}
    expected_roi_count = None
    selected_site = None

    def exclude(rec, site, t_full, reason, detail="-"):
        excluded.append({
            "id": rec["id"],
            "group": rec["group"],
            "site": site,
            "T": t_full,
            "reason": reason,
            "detail": detail,
        })
        stats[rec["group"]][reason] += 1

    print("\nPass 2: processing samples")
    for rec in tqdm(records, desc="Pass2-process"):
        sub_id = rec["id"]
        group = rec["group"]
        row = rec["row"]
        site = parse_site_from_id(sub_id)

        if site not in eligible_sites:
            site_drop_skip[site] += 1
            exclude(rec, site, -1, "site_filter", dropped_sites.get(site, "-"))
            continue

        if group == "MDD":
            hamd = get_hamd(row, hamd_col)
            sex_col = mdd_sex_col
            age_col = mdd_age_col
            if hamd is None:
                exclude(rec, site, -1, "no_hamd")
                continue
        else:
            hamd = 0.0
            sex_col = nc_sex_col
            age_col = nc_age_col

        sex_raw = row.get(sex_col) if sex_col is not None else None
        if norm_sex(sex_raw) == "NaN":
            exclude(rec, site, -1, "no_sex")
            continue

        mat_path = find_mat_path(sub_id, args.mat_dir, mat_index)
        if mat_path is None:
            exclude(rec, site, -1, "no_mat")
            continue

        try:
            _sig_key, signal = load_roi_signal(mat_path)
            if signal.ndim != 2:
                exclude(rec, site, -1, "shape", f"signal ndim={signal.ndim}")
                continue
            t_full, n_cols = signal.shape
            if args.t_target > 0 and t_full < args.t_target:
                exclude(rec, site, t_full, "short_T", f"T={t_full} < {args.t_target}")
                continue

            roi_end = args.roi_end if args.roi_end is not None else n_cols
            if args.roi_start < 0 or roi_end > n_cols or args.roi_start >= roi_end:
                exclude(
                    rec,
                    site,
                    t_full,
                    "shape",
                    f"invalid ROI slice [{args.roi_start}, {roi_end}) for n_cols={n_cols}",
                )
                continue

            roi_signal = middle_window(signal, args.t_target)[:, args.roi_start:roi_end]
            if expected_roi_count is None:
                expected_roi_count = roi_signal.shape[1]
                print(f"\nDetected ROI count: {expected_roi_count}")
            elif roi_signal.shape[1] != expected_roi_count:
                exclude(rec, site, t_full, "shape", f"roi_count={roi_signal.shape[1]} expected={expected_roi_count}")
                continue

            stds = roi_signal.std(axis=0)
            dead_mask = stds == 0
            if np.any(dead_mask):
                dead_idx = np.where(dead_mask)[0].tolist()
                exclude(rec, site, t_full, "dead_roi", f"n_dead={len(dead_idx)}; idx={dead_idx}")
                continue

            with np.errstate(invalid="ignore", divide="ignore"):
                pcc = np.corrcoef(roi_signal.T)
            fc = fisher_z_transform_fc(pcc).astype(np.float32)

            label = np.array([1, 0], dtype=np.float32) if group == "NC" else np.array([0, 1], dtype=np.float32)
            data["id"].append(sub_id)
            data["label"].append(label)
            data["site"].append(site)
            data["hamd"].append(np.float32(hamd))
            data["T_orig"].append(np.int32(t_full))
            data[args.fc_key].append(fc)
            demo_rows[group].append({
                "id": sub_id,
                "site": site,
                "sex": sex_raw,
                "age": get_float(row, age_col),
                "hamd": hamd if group == "MDD" else None,
            })
            stats[group]["pass"] += 1
            by_site[group][site] += 1
            by_t[group][t_full] += 1
        except Exception as exc:
            exclude(rec, site, -1, "mat_err", str(exc))

    site_ranks = getattr(args, "site_ranks", None)
    if site_ranks:
        selected_site = restrict_to_ranked_sites(
            data=data,
            stats=stats,
            by_site=by_site,
            by_t=by_t,
            demo_rows=demo_rows,
            excluded=excluded,
            ranks=site_ranks,
        )
    elif getattr(args, "single_site", False):
        selected_site = restrict_to_largest_site(
            data=data,
            stats=stats,
            by_site=by_site,
            by_t=by_t,
            demo_rows=demo_rows,
            excluded=excluded,
        )

    final = {
        "id": np.asarray(data["id"]),
        "label": np.asarray(data["label"], dtype=np.float32),
        "site": np.asarray(data["site"]),
        "hamd": np.asarray(data["hamd"], dtype=np.float32),
        "T_orig": np.asarray(data["T_orig"], dtype=np.int32),
        args.fc_key: np.asarray(data[args.fc_key], dtype=np.float32),
    }

    print("\nSummary")
    for group in ("MDD", "NC"):
        print(f"[{group}] pass={stats[group]['pass']} skipped={dict((k, v) for k, v in stats[group].items() if k != 'pass')}")
    print(f"Rule-1 site dropped samples: {sum(site_drop_skip.values())} {dict(site_drop_skip)}")

    print("\nBy site (passed)")
    print(f"{'site':<12}{'MDD':>8}{'NC':>8}{'total':>8}")
    all_pass_sites = sorted(set(by_site["MDD"]) | set(by_site["NC"]), key=site_sort_key)
    for site in all_pass_sites:
        n_mdd = by_site["MDD"][site]
        n_nc = by_site["NC"][site]
        print(f"{site:<12}{n_mdd:>8}{n_nc:>8}{n_mdd + n_nc:>8}")

    print("\nOriginal T distribution (passed)")
    all_t = sorted(set(by_t["MDD"]) | set(by_t["NC"]))
    print(f"{'T':<8}{'MDD':>8}{'NC':>8}{'total':>8}")
    for t_full in all_t:
        n_mdd = by_t["MDD"][t_full]
        n_nc = by_t["NC"][t_full]
        print(f"{t_full:<8}{n_mdd:>8}{n_nc:>8}{n_mdd + n_nc:>8}")

    print("\nDemographics of final saved samples")
    for group in ("MDD", "NC"):
        print(f"\n[{group}] overall")
        for line in summarize_demo(demo_rows[group], with_hamd=(group == "MDD")):
            print(f"  {line}")
        group_sites = sorted({row["site"] for row in demo_rows[group]}, key=site_sort_key)
        for site in group_sites:
            rows_site = [row for row in demo_rows[group] if row["site"] == site]
            print(f"  -- {site}")
            for line in summarize_demo(rows_site, with_hamd=(group == "MDD")):
                print(f"       {line}")

    reason_count = Counter(rec["reason"] for rec in excluded)
    print("\nExcluded samples")
    print(f"total={len(excluded)} reason_counts={dict(reason_count)}")
    print("id\tgroup\tsite\tT_full\treason\tdetail")
    for rec in excluded:
        print(f"{rec['id']}\t{rec['group']}\t{rec['site']}\t{rec['T']}\t{rec['reason']}\t{rec['detail']}")

    excluded_path = os.path.splitext(args.output)[0] + ".excluded.txt"
    with open(excluded_path, "w", encoding="utf-8") as handle:
        handle.write("# DIRECT2 preprocessing excluded samples\n")
        handle.write("# columns: id\tgroup\tsite\tT_full\treason\tdetail\n")
        handle.write(f"# dropped_sites={dropped_sites}\n")
        if selected_site is not None:
            handle.write(f"# selected_site={selected_site}\n")
        handle.write(f"# reason_counts={dict(reason_count)}\n")
        for rec in excluded:
            handle.write(
                f"{rec['id']}\t{rec['group']}\t{rec['site']}\t{rec['T']}\t{rec['reason']}\t{rec['detail']}\n"
            )
    print(f"Excluded list written to: {excluded_path}")

    if args.dry_run:
        print("DRY RUN: npz was not written.")
        return

    os.makedirs(os.path.dirname(os.path.abspath(args.output)) or ".", exist_ok=True)
    print(f"\nSaving npz: {args.output}")
    np.savez(args.output, **final)
    print("Saved.")
    print(f"keys: {list(final.keys())}")
    for key, value in final.items():
        print(f"{key:<10} shape={value.shape} dtype={value.dtype}")
    if final[args.fc_key].size:
        fc = final[args.fc_key]
        diag = np.diagonal(fc, axis1=1, axis2=2)
        print(f"{args.fc_key} finite={bool(np.isfinite(fc).all())} diag_abs_max={float(np.max(np.abs(diag))):.6g}")


def inspect_npz(path):
    print(f"Inspecting: {path}")
    with np.load(path, allow_pickle=True) as data:
        print(f"keys: {data.files}")
        for key in data.files:
            arr = data[key]
            print(f"{key:<10} shape={arr.shape} dtype={arr.dtype}")
        if "label" in data.files:
            label = data["label"]
            if label.ndim == 2 and label.shape[1] == 2:
                print(f"NC={int((label[:, 0] == 1).sum())} MDD={int((label[:, 1] == 1).sum())}")
        if "site" in data.files:
            print(f"site dist={dict(Counter(data['site'].tolist()))}")


def build_parser():
    parser = argparse.ArgumentParser(description="Preprocess DIRECT2 ROI signals into BrainNetCNN-compatible npz.")
    parser.add_argument("--mat-dir", default=DEFAULT_MAT_DIR)
    parser.add_argument("--nc-xlsx", default=DEFAULT_NC_XLSX)
    parser.add_argument("--mdd-xlsx", default=DEFAULT_MDD_XLSX)
    parser.add_argument("--nc-sheet", type=parse_sheet, default=0)
    parser.add_argument("--mdd-sheet", type=parse_sheet, default=0)
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    parser.add_argument("--t-target", type=int, default=140, help="middle crop length; 0 disables time cropping")
    parser.add_argument("--roi-start", type=int, default=DEFAULT_ROI_START, help="0-based inclusive ROI column start")
    parser.add_argument("--roi-end", type=int, default=DEFAULT_ROI_END, help="0-based exclusive ROI column end; default uses first 116 columns")
    parser.add_argument("--fc-key", default="aal_pcc", help="npz key for FC; keep aal_pcc for existing loader compatibility")
    parser.add_argument("--no-site-filter", action="store_true", help="do not drop whole sites whose min T is below t-target")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--inspect", nargs="?", const=DEFAULT_OUTPUT, help="inspect an existing npz and exit")
    return parser


def main():
    args = build_parser().parse_args()
    if args.inspect:
        inspect_npz(args.inspect)
        return

    for path_name in ("mat_dir", "nc_xlsx", "mdd_xlsx"):
        path = getattr(args, path_name)
        if not os.path.exists(path):
            raise FileNotFoundError(f"{path_name} not found: {path}")

    stats_path = os.path.splitext(args.output)[0] + ".stats.txt"
    old_stdout = sys.stdout
    with open(stats_path, "w", encoding="utf-8") as stats_file:
        sys.stdout = Tee(old_stdout, stats_file)
        try:
            process_direct2(args)
        finally:
            sys.stdout = old_stdout
    print(f"Stats saved to: {stats_path}")


if __name__ == "__main__":
    main()
