import os
import re
import sys
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
import scipy.io as sio
from tqdm import tqdm


class _Tee:
    
    def __init__(self, *streams):
        self.streams = streams

    def write(self, s):
        for st in self.streams:
            try:
                st.write(s)
            except Exception:
                pass
        return len(s)

    def flush(self):
        for st in self.streams:
            try:
                st.flush()
            except Exception:
                pass




#   117~212  : Harvard-Oxford cortical
#   213~228  : Harvard-Oxford subcortical
#   229~428  : Craddock CC200
#   429~1408 : Zalesky 980
#   1409~1568: Dosenbach 160
#   1569     : Global signal
#   1570~1833: Power 264
#   1834~2233: Schaefer 400
AAL_SLICE = slice(0, 116)
AAL_N_ROI = 116
FISHER_Z_CLIP_EPS = 1e-7



DRY_RUN = False



HAMD_TOTAL_CANDIDATES = ['HAMD']


SUBSET_SITES = frozenset({'S20'})



#   No depression (0-7) / Mild (8-16) / Moderate (17-23) / Severe (>=24)
HAMD17_BINS = [
    (0,   7,        'No depression  (0-7)'),
    (8,   16,       'Mild           (8-16)'),
    (17,  23,       'Moderate       (17-23)'),
    (24,  10 ** 9,  'Severe         (>=24)'),
]


def _hamd_band(h):
    for lo, hi, label in HAMD17_BINS:
        if lo <= h <= hi:
            return label
    return 'Unknown'


def fisher_z_transform_fc(pcc):
    """Pearson r FC -> Fisher z FC, with finite values and zero diagonal."""
    pcc = np.asarray(pcc, dtype=np.float64)
    pcc = np.nan_to_num(pcc, nan=0.0, posinf=0.0, neginf=0.0)
    pcc = np.clip(pcc, -1.0 + FISHER_Z_CLIP_EPS, 1.0 - FISHER_Z_CLIP_EPS)
    z = np.arctanh(pcc)
    z = np.nan_to_num(z, nan=0.0, posinf=0.0, neginf=0.0)
    np.fill_diagonal(z, 0.0)
    return z


def _norm_sex(v):
    
    if v is None or pd.isna(v):
        return 'NaN'
    s = str(v).strip().lower()
    if s in ('1', 'm', 'male'):
        return 'M'
    if s in ('2', 'f', 'female'):
        return 'F'
    try:
        fi = int(float(s))
        if fi == 1:
            return 'M'
        if fi == 2:
            return 'F'
    except (TypeError, ValueError):
        pass
    return str(v)


def find_hamd_total_col(df):
    cols = list(df.columns)
    for k in HAMD_TOTAL_CANDIDATES:
        if k in cols:
            return k
    norm = {c: re.sub(r'\s+', '', str(c)).lower() for c in cols}
    for c, n in norm.items():
        if ('hamd' in n or 'hdrs' in n) and ('total' in n or '\u603b\u5206' in n or n.endswith('17')):
            return c
    for c, n in norm.items():
        if n == 'hamd':
            return c
    return None


def find_site_col(df):
    for k in ['Site', 'site', 'SITE', 'Site_ID', 'SiteID']:
        if k in df.columns:
            return k
    return None


def parse_site_from_id(sub_id):
    
    s = str(sub_id).strip()
    m = re.match(r'^[Ss](\d+)[-_]', s)
    if m:
        return f"S{int(m.group(1))}"
    parts = re.split(r'[-_]', s)
    return parts[0] if parts else 'Unknown'


def _site_sort_key(s):
    m = re.match(r'^S(\d+)$', str(s))
    return (0, int(m.group(1))) if m else (1, str(s))


def get_hamd_value(row, hamd_col):
    if hamd_col is None:
        return None
    v = row.get(hamd_col, None)
    if v is None or pd.isna(v):
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def process_aal_with_site_hamd(excel_path, mat_dir, output_path):
    print(f"Reading: {excel_path}")
    try:
        df_mdd = pd.read_excel(excel_path, sheet_name='MDD')
        df_controls = pd.read_excel(excel_path, sheet_name='Controls')
    except Exception as e:
        print(f"Excel read error: {e}")
        return

    hamd_col_mdd = find_hamd_total_col(df_mdd)
    hamd_col_ctrl = find_hamd_total_col(df_controls)
    site_col_mdd = find_site_col(df_mdd)
    site_col_ctrl = find_site_col(df_controls)
    print(f"HAMD col  (MDD)     : {hamd_col_mdd}")
    print(f"HAMD col  (Controls): {hamd_col_ctrl}   [Controls are exempt from HAMD filtering; HAMD is fixed at 0]")
    print(f"Site col  (MDD)     : {site_col_mdd}   [None -> inferred from ID]")
    print(f"Site col  (Controls): {site_col_ctrl}   [None -> inferred from ID]")
    print(f"DRY_RUN = {DRY_RUN}  (True = statistics only; do not write npz)")

    
    rules_lines = [
        "Sample selection rules (applied in order):",
        f"  1) Site filter: keep only samples whose site in "
        f"{sorted(SUBSET_SITES, key=_site_sort_key)}",
        "  2) mat file must exist (ROISignals_<ID>.mat under mat_dir)",
        f"  3) Atlas slice valid: mat column count >= {AAL_N_ROI} "
        f"(AAL columns 1..{AAL_N_ROI}, Python slice [0:{AAL_N_ROI}])",
        "  4) Drop sample if ANY AAL ROI has zero-variance BOLD time series",
        "  5) MDD: HAMD must be a valid number; Controls: exempt (HAMD = 0)",
        "  Output npz keys: id / label / site / hamd / aal_pcc",
        "  aal_pcc stores Fisher-z transformed Pearson FC; main diagonal is set to 0.",
        "  Samples failing rule 1 are not counted/listed.",
        "  Samples failing rules 2-5 are listed in .excluded.txt with a 'reason' column.",
    ]
    print("\n" + "=" * 72)
    for ln in rules_lines:
        print(ln)
    print("=" * 72)

    data_dict = {
        'id': [],
        'label': [],
        'site': [],
        'hamd': [],
        'aal_pcc': [],
    }

    stat = {
        'MDD':  {'pass': 0, 'no_hamd': 0, 'no_mat': 0, 'shape': 0, 'mat_err': 0,
                 'dead': 0,
                 'by_site': Counter(), 'by_T': Counter(),
                 'by_site_T': defaultdict(Counter),
                 'demo': []},   
        'Ctrl': {'pass': 0, 'no_hamd': 0, 'no_mat': 0, 'shape': 0, 'mat_err': 0,
                 'dead': 0,
                 'by_site': Counter(), 'by_T': Counter(),
                 'by_site_T': defaultdict(Counter),
                 'demo': []},
    }

    
    excluded_records = []

    def _exclude(sub_id, grp, site, T, reason, detail):
        excluded_records.append({
            'id': sub_id, 'group': grp, 'site': site, 'T': T,
            'reason': reason, 'detail': detail,
        })

    def process_sample(row, is_mdd, hamd_col, site_col):
        grp = 'MDD' if is_mdd else 'Ctrl'
        sub_id = str(row['ID']).strip()

        
        if site_col is not None and not pd.isna(row.get(site_col, None)):
            site = str(row[site_col]).strip()
        else:
            site = parse_site_from_id(sub_id)

        
        if site not in SUBSET_SITES:
            return False

        
        mat_filename = f"ROISignals_{sub_id}.mat"
        mat_file_path = os.path.join(mat_dir, mat_filename)
        if not os.path.exists(mat_file_path):
            stat[grp]['no_mat'] += 1
            _exclude(sub_id, grp, site, -1, 'no_mat', '-')
            return False

        label = np.array([0, 1], dtype=np.float32) if is_mdd else np.array([1, 0], dtype=np.float32)

        try:
            mat_data = sio.loadmat(mat_file_path)
            signal_key = None
            for k in mat_data.keys():
                if not k.startswith('__'):
                    signal_key = k
                    break
            if signal_key is None:
                stat[grp]['mat_err'] += 1
                _exclude(sub_id, grp, site, -1, 'mat_err', 'no signal key')
                return False

            full_signal = mat_data[signal_key]
            time_points, n_rois = full_signal.shape

            
            if n_rois < AAL_N_ROI:
                stat[grp]['shape'] += 1
                _exclude(sub_id, grp, site, time_points, 'shape',
                         f'n_rois={n_rois}<{AAL_N_ROI}')
                return False

            roi_sig = full_signal[:, AAL_SLICE]
            if roi_sig.shape[1] != AAL_N_ROI:
                print(f"Shape error: {sub_id}, {roi_sig.shape}")
                stat[grp]['shape'] += 1
                _exclude(sub_id, grp, site, time_points, 'shape', str(roi_sig.shape))
                return False
            roi_sig_t = roi_sig.T  # (116, T)

            
            stds = roi_sig_t.std(axis=1)
            dead_mask = (stds == 0)
            n_dead = int(dead_mask.sum())
            if n_dead > 0:
                dead_idx = np.where(dead_mask)[0].tolist()
                stat[grp]['dead'] += 1
                _exclude(sub_id, grp, site, time_points, 'dead_roi',
                         f'n_dead={n_dead};idx=[{",".join(str(i) for i in dead_idx)}]')
                return False

            
            if is_mdd:
                hamd_val = get_hamd_value(row, hamd_col)
                if hamd_val is None:
                    stat[grp]['no_hamd'] += 1
                    _exclude(sub_id, grp, site, time_points, 'no_hamd', '-')
                    return False
            else:
                hamd_val = 0.0

            
            stat[grp]['pass'] += 1
            stat[grp]['by_site'][site] += 1
            stat[grp]['by_T'][time_points] += 1
            stat[grp]['by_site_T'][site][time_points] += 1

            
            sex_raw = row.get('Sex', None) if 'Sex' in row.index else None
            age_raw = row.get('Age', None) if 'Age' in row.index else None
            try:
                age_val = float(age_raw) if not pd.isna(age_raw) else None
            except (TypeError, ValueError):
                age_val = None
            stat[grp]['demo'].append((site, sex_raw, age_val, hamd_val))

            if DRY_RUN:
                return True

            
            with np.errstate(invalid='ignore', divide='ignore'):
                pcc = np.corrcoef(roi_sig_t)
            pcc = fisher_z_transform_fc(pcc)

            data_dict['id'].append(sub_id)
            data_dict['label'].append(label)
            data_dict['site'].append(site)
            data_dict['hamd'].append(np.float32(hamd_val))
            data_dict['aal_pcc'].append(pcc.astype(np.float32))
            return True

        except Exception as e:
            print(f"Error ({sub_id}): {e}")
            stat[grp]['mat_err'] += 1
            _exclude(sub_id, grp, site, -1, 'mat_err', str(e))
            return False

    print("Processing MDD...")
    for _, row in tqdm(df_mdd.iterrows(), total=df_mdd.shape[0], desc="MDD"):
        process_sample(row, is_mdd=True, hamd_col=hamd_col_mdd, site_col=site_col_mdd)

    print("Processing Controls...")
    for _, row in tqdm(df_controls.iterrows(), total=df_controls.shape[0], desc="Ctrl"):
        process_sample(row, is_mdd=False, hamd_col=hamd_col_ctrl, site_col=site_col_ctrl)

    
    sep = "=" * 72
    print("\n" + sep)
    print("Summary")
    print(sep)
    for grp in ('MDD', 'Ctrl'):
        s = stat[grp]
        print(f"[{grp}]  pass={s['pass']:5d}  | skipped: "
              f"no_hamd={s['no_hamd']:4d}  no_mat={s['no_mat']:4d}  "
              f"shape={s['shape']:3d}  mat_err={s['mat_err']:3d}  dead={s['dead']:3d}")
    n_mdd, n_ctrl = stat['MDD']['pass'], stat['Ctrl']['pass']
    print(f"Total passed: {n_mdd + n_ctrl}  (MDD={n_mdd}, Ctrl={n_ctrl})")

    
    merged = defaultdict(Counter)
    for g in ('MDD', 'Ctrl'):
        for site, c in stat[g]['by_site_T'].items():
            merged[site].update(c)

    def _t_str(tc):
        if not tc:
            return '-'
        if len(tc) == 1:
            return str(next(iter(tc)))
        return '/'.join(f"{t}:{tc[t]}" for t in sorted(tc.keys()))

    print("\n--- By site ---")
    all_sites = sorted(set(stat['MDD']['by_site']) | set(stat['Ctrl']['by_site']),
                       key=_site_sort_key)
    print(f"{'site':<10}{'MDD':>7}{'Ctrl':>7}{'total':>8}  {'T':<20}")
    for s in all_sites:
        a = stat['MDD']['by_site'].get(s, 0)
        b = stat['Ctrl']['by_site'].get(s, 0)
        print(f"{s:<10}{a:>7}{b:>7}{a + b:>8}  {_t_str(merged.get(s, Counter())):<20}")
    print(f"{'TOTAL':<10}{n_mdd:>7}{n_ctrl:>7}{n_mdd + n_ctrl:>8}")
    print(f"distinct sites: MDD={len(stat['MDD']['by_site'])}, "
          f"Ctrl={len(stat['Ctrl']['by_site'])}, union={len(all_sites)}")

    print("\n--- Timepoints distribution ---")
    all_T = sorted(set(stat['MDD']['by_T']) | set(stat['Ctrl']['by_T']))
    print(f"{'T':<8}{'MDD':>7}{'Ctrl':>7}{'total':>8}")
    for t in all_T:
        a = stat['MDD']['by_T'].get(t, 0)
        b = stat['Ctrl']['by_T'].get(t, 0)
        print(f"{t:<8}{a:>7}{b:>7}{a + b:>8}")
    print(f"distinct T values: {len(all_T)}  -> {all_T}")

    print("\n--- Per-site timepoints (check within-site T consistency) ---")
    print(f"{'site':<10}{'n_T':>5}  {'T->count':<40}{'total':>8}")
    for s in sorted(merged.keys(), key=_site_sort_key):
        c = merged[s]
        items = ', '.join(f'{t}:{c[t]}' for t in sorted(c.keys()))
        print(f"{s:<10}{len(c):>5}  {items:<40}{sum(c.values()):>8}")
    inconsistent = sorted([s for s, c in merged.items() if len(c) > 1], key=_site_sort_key)
    if inconsistent:
        print(f"\nSites with inconsistent within-site T ({len(inconsistent)}): {inconsistent}")
    else:
        print("\nAll sites have consistent within-site T")

    
    
    
    print("\n" + sep)
    print(f"Demographics of FINAL SAVED samples (written to npz)")
    print(f"  sites             = {sorted(SUBSET_SITES, key=_site_sort_key)}")
    print(f"  n (MDD saved)     = {stat['MDD']['pass']}")
    print(f"  n (Ctrl saved)    = {stat['Ctrl']['pass']}")
    print(f"  n (total saved)   = {stat['MDD']['pass'] + stat['Ctrl']['pass']}")
    print(f"  ({len(excluded_records)} excluded samples are omitted from all statistics below; see .excluded.txt)")
    print(sep)


    def _summarize_demo(rows, with_hamd=False):
        
        n = len(rows)
        sex_norm = Counter(_norm_sex(r[1]) for r in rows)
        sex_raw  = Counter(r[1] if not pd.isna(r[1]) else 'NaN' for r in rows)
        ages = [r[2] for r in rows if r[2] is not None]

        lines = [f"n={n}"]
        lines.append("Sex (normalized): " +
                     ', '.join(f"{k}={sex_norm[k]}" for k in sorted(sex_norm.keys())))
        lines.append("Sex (raw)       : " +
                     ', '.join(f"{k!r}:{sex_raw[k]}" for k in sorted(sex_raw.keys(), key=str)))
        if ages:
            arr = np.array(ages, dtype=np.float64)
            lines.append(f"Age             : n={len(ages)}, mean={arr.mean():.2f}, "
                         f"std={arr.std(ddof=0):.2f}, median={np.median(arr):.1f}, "
                         f"range=[{arr.min():.1f}, {arr.max():.1f}]")
        else:
            lines.append("Age             : no age values")

        if with_hamd:
            hamds = [r[3] for r in rows if r[3] is not None]
            if hamds:
                harr = np.array(hamds, dtype=np.float64)
                lines.append(f"HAMD-17         : n={len(hamds)}, mean={harr.mean():.2f}, "
                             f"std={harr.std(ddof=0):.2f}, median={np.median(harr):.1f}, "
                             f"range=[{harr.min():.1f}, {harr.max():.1f}]")
                band_cnt = Counter(_hamd_band(h) for h in hamds)
                n_h = len(hamds)
                for _lo, _hi, label in HAMD17_BINS:
                    c = band_cnt.get(label, 0)
                    pct = 100.0 * c / n_h
                    lines.append(f"    {label:<22}: {c:4d}  ({pct:5.1f}%)")
            else:
                lines.append("HAMD-17         : no HAMD values")
        return lines

    for grp in ('MDD', 'Ctrl'):
        rows_all = stat[grp]['demo']
        
        with_hamd = (grp == 'MDD')
        print(f"\n[{grp}] overall")
        for ln in _summarize_demo(rows_all, with_hamd=with_hamd):
            print(f"  {ln}")
        for s in sorted(SUBSET_SITES, key=_site_sort_key):
            rows_s = [r for r in rows_all if r[0] == s]
            if not rows_s:
                print(f"  -- {s}: n=0")
                continue
            print(f"  -- {s}")
            for ln in _summarize_demo(rows_s, with_hamd=with_hamd):
                print(f"       {ln}")

    
    excluded_path = os.path.splitext(output_path)[0] + ".excluded.txt"
    n_excl_mdd = sum(1 for r in excluded_records if r['group'] == 'MDD')
    n_excl_ctrl = sum(1 for r in excluded_records if r['group'] == 'Ctrl')
    
    reason_cnt = Counter(r['reason'] for r in excluded_records)
    print(f"\nExcluded (after site filter): total={len(excluded_records)}  "
          f"MDD={n_excl_mdd}  Ctrl={n_excl_ctrl}")
    print(f"  by reason: {dict(reason_cnt)}")
    with open(excluded_path, 'w', encoding='utf-8') as fx:
        fx.write("# REST-meta-MDD AAL preprocessing - excluded samples\n")
        fx.write("# (Samples in SUBSET_SITES that were dropped by rules 2-5; "
                 "rule-1 (site) failures are NOT listed.)\n")
        fx.write("#\n")
        for ln in rules_lines:
            fx.write(f"# {ln}\n")
        fx.write("#\n")
        fx.write(f"# n_excluded_total = {len(excluded_records)} "
                 f"(MDD={n_excl_mdd}, Ctrl={n_excl_ctrl})\n")
        fx.write(f"# by reason: {dict(reason_cnt)}\n")
        fx.write("# reasons: no_mat | shape | dead_roi | no_hamd | mat_err\n")
        fx.write("# columns (TAB-separated): id  group  site  T  reason  detail\n")
        for r in excluded_records:
            fx.write(f"{r['id']}\t{r['group']}\t{r['site']}\t{r['T']}\t"
                     f"{r['reason']}\t{r['detail']}\n")
    print(f"Excluded list written to {excluded_path}")

    if DRY_RUN:
        print("\n[DRY_RUN] Statistics only; no npz file was written. Set DRY_RUN to False and rerun after verification.")
        return

    
    final = {
        'id':      np.array(data_dict['id']),
        'label':   np.array(data_dict['label'], dtype=np.float32),
        'site':    np.array(data_dict['site']),
        'hamd':    np.array(data_dict['hamd'], dtype=np.float32),
        'aal_pcc': np.array(data_dict['aal_pcc'], dtype=np.float32),
    }
    print(f"Saving to {output_path}...")
    np.savez(output_path, **final)
    print("Saved.")

    
    print("\n" + sep)
    print("Final saved samples (in npz)")
    print(sep)
    print(f"path        : {output_path}")
    print(f"keys        : {list(final.keys())}")
    print(f"id      shape={final['id'].shape}   dtype={final['id'].dtype}")
    print(f"label   shape={final['label'].shape}   dtype={final['label'].dtype}")
    print(f"site    shape={final['site'].shape}   dtype={final['site'].dtype}")
    print(f"hamd    shape={final['hamd'].shape}   dtype={final['hamd'].dtype}")
    print(f"aal_pcc shape={final['aal_pcc'].shape}   dtype={final['aal_pcc'].dtype}")
    print("aal_pcc transform: Pearson r -> Fisher z; main diagonal = 0")
    n_total = len(final['id'])
    print(f"\nn_total       = {n_total}  (MDD={n_mdd}, Ctrl={n_ctrl})")
    print(f"n_excluded    = {len(excluded_records)}  "
          f"(MDD={n_excl_mdd}, Ctrl={n_excl_ctrl})  -> see {excluded_path}")
    print(f"n_sites_saved = {len(set(final['site'].tolist()))}")
    saved_T = sorted(set(stat['MDD']['by_T']) | set(stat['Ctrl']['by_T']))
    print(f"T values      = {saved_T}")
    
    hamd_mdd = final['hamd'][final['label'][:, 1] == 1]
    if len(hamd_mdd):
        print(f"HAMD-17 (MDD) : n={len(hamd_mdd)}, mean={hamd_mdd.mean():.2f}, "
              f"std={hamd_mdd.std(ddof=0):.2f}, median={np.median(hamd_mdd):.1f}, "
              f"range=[{hamd_mdd.min():.1f}, {hamd_mdd.max():.1f}]")
        band_cnt = Counter(_hamd_band(float(h)) for h in hamd_mdd)
        for _lo, _hi, label in HAMD17_BINS:
            c = band_cnt.get(label, 0)
            pct = 100.0 * c / len(hamd_mdd)
            print(f"    {label:<22}: {c:5d}  ({pct:5.1f}%)")


mat_folder = r"/path/to/REST-meta-MDD/ROISignals_FunImgARCWF/"
excel_file = r"/path/to/REST-meta-MDD/REST-meta-MDD-PhenotypicData_WithHAMDSubItem_V4.xlsx"
output_file = "./rest-meta-mdd_aal_s20.npz"

stats_file = os.path.splitext(output_file)[0] + ".stats.txt"


def scan_site_shapes(excel_path, mat_dir):
    
    print(f"Reading: {excel_path}")
    df_mdd = pd.read_excel(excel_path, sheet_name='MDD')
    df_ctrl = pd.read_excel(excel_path, sheet_name='Controls')

    site_col_mdd = find_site_col(df_mdd)
    site_col_ctrl = find_site_col(df_ctrl)
    print(f"Site col (MDD)     : {site_col_mdd}   [None -> inferred from ID]")
    print(f"Site col (Controls): {site_col_ctrl}   [None -> inferred from ID]")

    # site -> {'MDD': Counter[(T,n_rois)], 'Ctrl': Counter[(T,n_rois)]}
    site_shape = defaultdict(lambda: {'MDD': Counter(), 'Ctrl': Counter()})
    site_missing = defaultdict(lambda: {'MDD': 0, 'Ctrl': 0})
    site_err = defaultdict(lambda: {'MDD': 0, 'Ctrl': 0})

    def _scan(df, site_col, grp):
        for _, row in tqdm(df.iterrows(), total=df.shape[0], desc=grp):
            sub_id = str(row['ID']).strip()
            if site_col is not None and not pd.isna(row.get(site_col, None)):
                site = str(row[site_col]).strip()
            else:
                site = parse_site_from_id(sub_id)

            mat_path = os.path.join(mat_dir, f"ROISignals_{sub_id}.mat")
            if not os.path.exists(mat_path):
                site_missing[site][grp] += 1
                continue
            try:
                mat_data = sio.loadmat(mat_path)
                signal_key = next((k for k in mat_data.keys() if not k.startswith('__')), None)
                if signal_key is None:
                    site_err[site][grp] += 1
                    continue
                shp = tuple(mat_data[signal_key].shape)
                site_shape[site][grp][shp] += 1
            except Exception as e:
                print(f"  mat_err ({sub_id}): {e}")
                site_err[site][grp] += 1

    _scan(df_mdd, site_col_mdd, 'MDD')
    _scan(df_ctrl, site_col_ctrl, 'Ctrl')

    all_sites = sorted(
        set(site_shape) | set(site_missing) | set(site_err),
        key=_site_sort_key,
    )

    sep = "=" * 96
    print("\n" + sep)
    print("Per-site mat shape (T, n_rois) distribution")
    print(sep)
    print(f"{'site':<8}{'group':<6}{'n_ok':>6}{'miss':>6}{'err':>6}  shape -> count")
    print("-" * 96)
    for s in all_sites:
        for grp in ('MDD', 'Ctrl'):
            c = site_shape[s][grp]
            n_ok = sum(c.values())
            miss = site_missing[s][grp]
            err = site_err[s][grp]
            if n_ok == 0 and miss == 0 and err == 0:
                continue
            items = ', '.join(f"{shp}:{cnt}" for shp, cnt in sorted(c.items())) or '-'
            print(f"{s:<8}{grp:<6}{n_ok:>6}{miss:>6}{err:>6}  {items}")
    print(sep)

    print("\n--- Per-site union (MDD+Ctrl) shape summary ---")
    print(f"{'site':<8}{'n_ok':>6}{'distinct_shapes':>18}  shapes")
    for s in all_sites:
        merged = Counter()
        for grp in ('MDD', 'Ctrl'):
            merged.update(site_shape[s][grp])
        n_ok = sum(merged.values())
        if n_ok == 0:
            continue
        shapes_str = ', '.join(f"{shp}:{cnt}" for shp, cnt in sorted(merged.items()))
        print(f"{s:<8}{n_ok:>6}{len(merged):>18}  {shapes_str}")


def inspect_npz(path):
    
    print(f"Inspecting: {path}")
    if not os.path.exists(path):
        print(f"  File not found: {path}")
        return
    print(f"  file size : {os.path.getsize(path) / 1024 / 1024:.2f} MB")
    with np.load(path, allow_pickle=True) as z:
        keys = list(z.files)
        print(f"  keys      : {keys}")
        print("-" * 72)
        print(f"  {'key':<10}{'shape':<24}{'dtype':<14}{'preview'}")
        print("-" * 72)
        for k in keys:
            arr = z[k]
            shp = str(arr.shape)
            dtp = str(arr.dtype)
            if arr.ndim == 0:
                preview = repr(arr.item())
            elif arr.ndim == 1:
                head = arr[:5].tolist() if len(arr) else []
                preview = f"{head}{'  ...' if len(arr) > 5 else ''}"
            else:
                preview = f"first[0] shape={arr[0].shape if len(arr) else None}"
            print(f"  {k:<10}{shp:<24}{dtp:<14}{preview}")
        print("-" * 72)
        
        if 'label' in keys:
            lab = z['label']
            if lab.ndim == 2 and lab.shape[1] == 2:
                n_mdd = int((lab[:, 1] == 1).sum())
                n_ctrl = int((lab[:, 0] == 1).sum())
                print(f"  label split   : MDD={n_mdd}  Ctrl={n_ctrl}  total={len(lab)}")
        if 'site' in keys:
            site_cnt = Counter(z['site'].tolist())
            print(f"  site dist     : {dict(sorted(site_cnt.items(), key=lambda kv: _site_sort_key(kv[0])))}")
        if 'hamd' in keys and 'label' in keys:
            lab = z['label']
            h = z['hamd']
            if lab.ndim == 2 and lab.shape[1] == 2 and len(h) == len(lab):
                h_mdd = h[lab[:, 1] == 1]
                if len(h_mdd):
                    print(f"  HAMD (MDD)    : n={len(h_mdd)} mean={h_mdd.mean():.2f} "
                          f"std={h_mdd.std(ddof=0):.2f} range=[{h_mdd.min():.1f}, {h_mdd.max():.1f}]")
        if 'aal_pcc' in keys:
            fc = z['aal_pcc']
            if fc.ndim == 3 and fc.shape[1] == fc.shape[2] and fc.shape[0] > 0:
                diag = np.diagonal(fc, axis1=1, axis2=2)
                print(
                    f"  aal_pcc check : finite={bool(np.isfinite(fc).all())}  "
                    f"diag_abs_max={float(np.max(np.abs(diag))):.6g}  "
                    f"range=[{float(np.min(fc)):.4f}, {float(np.max(fc)):.4f}]"
                )
                print("  aal_pcc note  : Fisher-z transformed Pearson FC; diagonal should be 0")


if __name__ == "__main__":
    
    
    
    
    
    if len(sys.argv) >= 2 and sys.argv[1] == 'inspect':
        npz_path = sys.argv[2] if len(sys.argv) >= 3 else output_file
        inspect_npz(npz_path)
    elif len(sys.argv) >= 2 and sys.argv[1] == 'shape':
        if not os.path.exists(mat_folder):
            print(f"Dir not found: {mat_folder}")
        elif not os.path.exists(excel_file):
            print(f"File not found: {excel_file}")
        else:
            scan_site_shapes(excel_file, mat_folder)
    elif not os.path.exists(mat_folder):
        print(f"Dir not found: {mat_folder}")
    elif not os.path.exists(excel_file):
        print(f"File not found: {excel_file}")
    else:
        
        f_stats = open(stats_file, 'w', encoding='utf-8')
        _old_stdout = sys.stdout
        sys.stdout = _Tee(_old_stdout, f_stats)
        try:
            process_aal_with_site_hamd(excel_file, mat_folder, output_file)
        finally:
            sys.stdout = _old_stdout
            f_stats.close()
        print(f"Stats saved to {stats_file}")
