import argparse
import ast
import csv
import json
import os
import re
import struct
from collections import Counter, defaultdict

import pandas as pd

DEFAULT_DATA_PATH = "/path/to/private_dataset/"


def read_xlsx_sheet_rows(xlsx_path, sheet_name=None):
    with pd.ExcelFile(xlsx_path, engine="openpyxl") as workbook:
        sheet_names = workbook.sheet_names
        if not sheet_names:
            raise ValueError(f"No sheets found in xlsx: {xlsx_path}")
        if sheet_name is None:
            use_name = sheet_names[0]
        elif sheet_name in sheet_names:
            use_name = sheet_name
        else:
            raise ValueError(
                f"Sheet '{sheet_name}' not found in {xlsx_path}. Available: {sheet_names}"
            )
        table = pd.read_excel(
            workbook,
            sheet_name=use_name,
            header=None,
            dtype=str,
            keep_default_na=False,
        )

    if table.empty:
        return use_name, []

    headers = [str(value).strip() for value in table.iloc[0].tolist()]
    header_to_column = {header: column for column, header in enumerate(headers) if header}
    out = []
    for row_index in range(1, len(table.index)):
        row = table.iloc[row_index]
        out.append(
            {
                header: str(row.iloc[column]).strip()
                for header, column in header_to_column.items()
            }
        )
    return use_name, out


def norm_key(s):
    return re.sub(r"[\s\-_]+", "", str(s).strip().lower())


def find_column(columns, candidates):
    col_map = {norm_key(c): c for c in columns}
    for cand in candidates:
        k = norm_key(cand)
        if k in col_map:
            return col_map[k]
    return None


def normalize_standard_id(s):
    raw = str(s).strip().upper().replace(" ", "")
    if not raw:
        return ""
    m = re.match(r"^NN_(\d+)_S(\d+)$", raw)
    if m:
        return f"NN_{int(m.group(1)):08d}_S{int(m.group(2)):03d}"
    return raw


def patient_id_from_standard_id(s):
    sid = normalize_standard_id(s)
    m = re.match(r"^NN_(\d+)_S(\d+)$", sid)
    if not m:
        return ""
    return str(int(m.group(1)))


def normalize_patient_id(s):
    raw = str(s).strip()
    if not raw:
        return ""
    try:
        return str(int(float(raw)))
    except Exception:
        return raw


def infer_npy_first_dim(npy_path):
    with open(npy_path, "rb") as f:
        magic = f.read(6)
        if magic != b"\x93NUMPY":
            raise ValueError(f"Invalid npy magic bytes: {npy_path}")
        major = f.read(1)[0]
        minor = f.read(1)[0]
        _ = minor
        if major == 1:
            header_len = struct.unpack("<H", f.read(2))[0]
        elif major in (2, 3):
            header_len = struct.unpack("<I", f.read(4))[0]
        else:
            raise ValueError(f"Unsupported npy version: {major}")
        header = f.read(header_len).decode("latin1")
        header_dict = ast.literal_eval(header)
        shape = header_dict.get("shape", ())
        if not shape:
            return 0
        return int(shape[0])


def infer_dataset_size(args):
    if args.data_path:
        label_file = os.path.join(args.data_path, args.label_file)
        if not os.path.isfile(label_file):
            raise FileNotFoundError(
                f"Cannot find label file: {label_file}. "
                f"Please check --data-path/--label-file."
            )
        return infer_npy_first_dim(label_file), label_file
    if int(args.dataset_size) > 0:
        return int(args.dataset_size), None
    raise ValueError("dataset size is unknown. Please set --data-path or --dataset-size > 0.")


def to_upper(s):
    return str(s).strip().upper()


def ensure_dir(path):
    if not os.path.isdir(path):
        os.makedirs(path, exist_ok=True)


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Match dataset-order samples (from anonymized HC+BD mapping rows) to clinical scales by "
            "'index' <-> 'standard_id', and output matched/unmatched report."
        )
    )
    parser.add_argument(
        "--mapping-xlsx",
        type=str,
        default="./Nanjing-sheet(final).xlsx",
        help="Path to the anonymized private-dataset mapping xlsx.",
    )
    parser.add_argument(
        "--mapping-sheet",
        type=str,
        default="final",
        help="Sheet name in mapping xlsx.",
    )
    parser.add_argument(
        "--scales-xlsx",
        type=str,
        default="./clinical_scales.xlsx",
        help="Path to the anonymized clinical scales xlsx.",
    )
    parser.add_argument(
        "--scales-sheet",
        type=str,
        default="Sheet5 (2)",
        help="Sheet name in scales xlsx.",
    )
    parser.add_argument(
        "--groups",
        type=str,
        default="HC,BD",
        help="Comma-separated groups kept from mapping table, in order list (e.g. HC,BD).",
    )
    parser.add_argument(
        "--dataset-size",
        type=int,
        default=0,
        help="Fallback dataset sample size when --data-path is empty or unavailable.",
    )
    parser.add_argument(
        "--data-path",
        type=str,
        default=DEFAULT_DATA_PATH,
        help="Directory containing label npy used to auto-infer dataset size.",
    )
    parser.add_argument(
        "--label-file",
        type=str,
        default="BD_HC_label.npy",
        help="Label npy filename under --data-path used for sample count inference.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="./result",
        help="Output directory for report files.",
    )
    parser.add_argument(
        "--head",
        type=int,
        default=30,
        help="How many unmatched standard_id examples to print.",
    )
    parser.add_argument(
        "--match-mode",
        type=str,
        default="standard_id",
        choices=["standard_id", "patient_id"],
        help=(
            "Matching key: 'standard_id' is strict same-session matching; "
            "'patient_id' is loose same-patient matching."
        ),
    )
    parser.add_argument(
        "--debug-group-overlap",
        action="store_true",
        help=(
            "Print group-wise standard_id overlap against scales for the whole mapping sheet "
            "(before --groups filtering), for sanity checking."
        ),
    )
    args = parser.parse_args()

    mapping_xlsx = os.path.abspath(args.mapping_xlsx)
    scales_xlsx = os.path.abspath(args.scales_xlsx)
    output_dir = os.path.abspath(args.output_dir)

    if not os.path.isfile(mapping_xlsx):
        raise FileNotFoundError(f"Mapping xlsx not found: {mapping_xlsx}")
    if not os.path.isfile(scales_xlsx):
        raise FileNotFoundError(f"Scales xlsx not found: {scales_xlsx}")

    dataset_size, inferred_from = infer_dataset_size(args)
    keep_groups = [to_upper(x) for x in args.groups.split(",") if str(x).strip() != ""]
    keep_groups_set = set(keep_groups)
    if not keep_groups:
        raise ValueError("--groups cannot be empty.")

    mapping_sheet_used, mapping_rows = read_xlsx_sheet_rows(mapping_xlsx, args.mapping_sheet)
    scales_sheet_used, scales_rows = read_xlsx_sheet_rows(scales_xlsx, args.scales_sheet)

    if not mapping_rows:
        raise ValueError(f"Mapping sheet '{mapping_sheet_used}' has no data rows.")
    if not scales_rows:
        raise ValueError(f"Scales sheet '{scales_sheet_used}' has no data rows.")

    map_cols = list(mapping_rows[0].keys())
    map_group_col = find_column(map_cols, ["group", "\u8bca\u65ad", "\u5206\u7ec4"])
    map_index_col = find_column(map_cols, ["index", "standard_id", "standardid"])
    map_id_col = find_column(map_cols, ["id", "pid", "patient_id"])

    if map_group_col is None:
        raise ValueError(f"Cannot find group column in mapping sheet. Columns: {map_cols}")
    if map_index_col is None:
        raise ValueError(f"Cannot find index/standard_id column in mapping sheet. Columns: {map_cols}")

    filtered = []
    mapping_group_count_with_sid = Counter()
    for row in mapping_rows:
        group_val = to_upper(row.get(map_group_col, ""))
        standard_id = normalize_standard_id(row.get(map_index_col, ""))
        if not standard_id:
            continue
        mapping_group_count_with_sid[group_val] += 1
        if group_val not in keep_groups_set:
            continue
        filtered.append(row)

    if len(filtered) < dataset_size:
        label_file_hint = os.path.basename(str(inferred_from or args.label_file)).upper()
        suggestion = ""
        if "MDD_HC" in label_file_hint:
            suggestion = "Suggestion: for MDD_HC_label.npy, use --groups \"HC,MDD\"."
        elif "BD_HC" in label_file_hint:
            suggestion = "Suggestion: for BD_HC_label.npy, use --groups \"HC,BD\"."
        raise ValueError(
            f"Filtered mapping rows ({len(filtered)}) < dataset_size ({dataset_size}). "
            f"Please check --mapping-sheet/--groups or dataset size.\n"
            f"Current groups: {keep_groups}\n"
            f"Mapping group counts(with valid index): {dict(mapping_group_count_with_sid)}\n"
            f"{suggestion}"
        )

    filtered_dataset_rows = filtered[:dataset_size]

    scales_cols = list(scales_rows[0].keys())
    sc_standard_col = find_column(scales_cols, ["standard_id", "standardid", "index"])
    sc_id_col = find_column(scales_cols, ["id", "pid", "patient_id"])
    sc_session_col = find_column(scales_cols, ["session_id", "session"])
    sc_diag_col = find_column(scales_cols, ["diagnosis", "diag"])

    if sc_standard_col is None:
        raise ValueError(f"Cannot find standard_id column in scales sheet. Columns: {scales_cols}")

    scales_by_standard = defaultdict(list)
    scales_by_patient = defaultdict(list)
    for row in scales_rows:
        sid = normalize_standard_id(row.get(sc_standard_col, ""))
        if sid:
            scales_by_standard[sid].append(row)
            pid_from_sid = patient_id_from_standard_id(sid)
            if pid_from_sid:
                scales_by_patient[pid_from_sid].append(row)
        if sc_id_col:
            pid = normalize_patient_id(row.get(sc_id_col, ""))
            if pid:
                scales_by_patient[pid].append(row)
    scales_sid_set = set(scales_by_standard.keys())

    debug_group_summary = {}
    if bool(args.debug_group_overlap):
        all_group_rows = defaultdict(list)
        for row in mapping_rows:
            g = to_upper(row.get(map_group_col, ""))
            sid = normalize_standard_id(row.get(map_index_col, ""))
            if g and sid:
                all_group_rows[g].append(sid)

        for g, sid_list in all_group_rows.items():
            sid_set = set(sid_list)
            inter = sid_set & scales_sid_set
            debug_group_summary[g] = {
                "mapping_rows_with_sid": len(sid_list),
                "mapping_sid_unique": len(sid_set),
                "matched_sid_unique_in_scales": len(inter),
                "matched_sid_examples_head": sorted(list(inter))[:10],
            }

    main_score_cols = [
        "HAMD-17_total_score",
        "HAMA_total_score",
        "YMRS_total_score",
        "BPRS_total_score",
        "PHQ-9_total_score",
        "GAD-7_total_score",
    ]
    available_main_score_cols = [c for c in main_score_cols if c in scales_cols]

    report_rows = []
    matched = 0
    group_total = Counter()
    group_matched = Counter()
    unmatched_sids = []
    duplicate_scale_sid_count = 0

    for ds_idx, row in enumerate(filtered_dataset_rows):
        group_val = to_upper(row.get(map_group_col, ""))
        standard_id = normalize_standard_id(row.get(map_index_col, ""))
        patient_id = patient_id_from_standard_id(standard_id)
        map_id_val = row.get(map_id_col, "") if map_id_col is not None else ""
        if args.match_mode == "standard_id":
            recs = scales_by_standard.get(standard_id, [])
        else:
            recs = scales_by_patient.get(patient_id, []) if patient_id else []
        is_matched = 1 if len(recs) > 0 else 0

        group_total[group_val] += 1
        if is_matched:
            matched += 1
            group_matched[group_val] += 1
        else:
            unmatched_sids.append(standard_id)

        if len(recs) > 1:
            duplicate_scale_sid_count += 1

        pick = recs[0] if recs else {}
        score_nonempty_count = 0
        for c in available_main_score_cols:
            if str(pick.get(c, "")).strip() != "":
                score_nonempty_count += 1

        report_rows.append(
            {
                "dataset_idx": ds_idx,
                "group": group_val,
                "mapping_id": map_id_val,
                "patient_id_from_standard_id": patient_id,
                "standard_id": standard_id,
                "matched_in_scales": is_matched,
                "scale_record_count": len(recs),
                "scale_id": pick.get(sc_id_col, "") if sc_id_col else "",
                "scale_session_id": pick.get(sc_session_col, "") if sc_session_col else "",
                "scale_diagnosis": pick.get(sc_diag_col, "") if sc_diag_col else "",
                "main_score_nonempty_count": score_nonempty_count,
                "HAMD-17_total_score": pick.get("HAMD-17_total_score", ""),
                "HAMA_total_score": pick.get("HAMA_total_score", ""),
                "YMRS_total_score": pick.get("YMRS_total_score", ""),
                "BPRS_total_score": pick.get("BPRS_total_score", ""),
                "PHQ-9_total_score": pick.get("PHQ-9_total_score", ""),
                "GAD-7_total_score": pick.get("GAD-7_total_score", ""),
            }
        )

    unmatched = dataset_size - matched
    coverage = (matched / dataset_size) if dataset_size > 0 else 0.0

    ensure_dir(output_dir)
    csv_path = os.path.join(output_dir, "scale_match_report.csv")
    summary_path = os.path.join(output_dir, "scale_match_summary.json")

    csv_fields = list(report_rows[0].keys()) if report_rows else []
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields)
        writer.writeheader()
        writer.writerows(report_rows)

    summary = {
        "mapping_xlsx": mapping_xlsx,
        "mapping_sheet": mapping_sheet_used,
        "scales_xlsx": scales_xlsx,
        "scales_sheet": scales_sheet_used,
        "match_mode": args.match_mode,
        "scales_standard_id_unique": len(scales_sid_set),
        "groups_used": keep_groups,
        "dataset_size": dataset_size,
        "dataset_size_inferred_from": inferred_from,
        "mapping_filtered_rows_before_cut": len(filtered),
        "mapping_rows_used_for_dataset": len(filtered_dataset_rows),
        "matched_count": matched,
        "unmatched_count": unmatched,
        "coverage_ratio": coverage,
        "group_total": dict(group_total),
        "group_matched": dict(group_matched),
        "group_unmatched": {g: group_total[g] - group_matched[g] for g in group_total},
        "duplicate_scale_sid_count_in_dataset_rows": duplicate_scale_sid_count,
        "unmatched_standard_id_head": unmatched_sids[: max(int(args.head), 0)],
        "debug_group_overlap_whole_mapping_sheet": debug_group_summary,
    }

    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("=== Scale Match Coverage ===")
    print(f"mapping sheet: {mapping_sheet_used}")
    print(f"scales sheet: {scales_sheet_used}")
    print(f"match_mode: {args.match_mode}")
    print(f"groups: {keep_groups}")
    print(f"dataset_size: {dataset_size}")
    if inferred_from:
        print(f"dataset_size inferred from: {inferred_from}")
    print(f"matched: {matched}")
    print(f"unmatched: {unmatched}")
    print(f"coverage: {coverage:.2%}")
    print(f"group_total: {dict(group_total)}")
    print(f"group_matched: {dict(group_matched)}")
    print(f"group_unmatched: {summary['group_unmatched']}")
    print(f"duplicate scale sid count (within dataset rows): {duplicate_scale_sid_count}")
    print(f"scales standard_id unique: {len(scales_sid_set)}")
    print(f"report csv: {csv_path}")
    print(f"summary json: {summary_path}")
    if bool(args.debug_group_overlap):
        print("group-wise overlap on whole mapping sheet:")
        for g in sorted(debug_group_summary.keys()):
            item = debug_group_summary[g]
            print(
                f"  - {g}: mapping_sid_unique={item['mapping_sid_unique']} | "
                f"matched_sid_unique_in_scales={item['matched_sid_unique_in_scales']} | "
                f"examples={item['matched_sid_examples_head'][:5]}"
            )
    if unmatched_sids:
        print(f"unmatched standard_id examples (head {min(len(unmatched_sids), args.head)}):")
        for sid in unmatched_sids[: max(int(args.head), 0)]:
            print(f"  - {sid}")


if __name__ == "__main__":
    main()
