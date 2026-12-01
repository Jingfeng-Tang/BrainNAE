import os
import sys

from fetch_direct2_aal_mulsite import Tee, build_parser, inspect_npz, process_direct2


DEFAULT_TWO_SITE_OUTPUT = "/path/to/DIRECT2/direct2_aal116_two-site_T140.npz"

# 0-based ranks into the descending per-site sample-count ordering.
# The largest site (rank 0) overlaps the REST-meta-MDD S20 site, so we instead keep
# the 2nd and 3rd largest sites and merge them into one two-site npz.
SECOND_THIRD_SITE_RANKS = (1, 2)


def build_two_site_parser():
    parser = build_parser()
    parser.description = (
        "Preprocess DIRECT2 ROI signals and save the 2nd and 3rd largest valid sites "
        "merged into one AAL116 npz (the largest site overlaps REST-meta-MDD S20)."
    )
    parser.set_defaults(output=DEFAULT_TWO_SITE_OUTPUT)
    for action in parser._actions:
        if action.dest == "inspect":
            action.const = DEFAULT_TWO_SITE_OUTPUT
            break
    return parser


def main():
    args = build_two_site_parser().parse_args()
    if args.inspect:
        inspect_npz(args.inspect)
        return

    for path_name in ("mat_dir", "nc_xlsx", "mdd_xlsx"):
        path = getattr(args, path_name)
        if not os.path.exists(path):
            raise FileNotFoundError(f"{path_name} not found: {path}")

    args.site_ranks = SECOND_THIRD_SITE_RANKS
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
