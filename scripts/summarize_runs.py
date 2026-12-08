"""Markdown results table from the files a main.py run leaves behind, one row per run.

Per run (tag) it reads, from --dir:
    per_pair_<tag>_ccs_eval.csv   ASR, PSNR, SSIM, victim queries           (main.py)
    fid_<tag>*.json               FID against the clean sources              (scripts/compute_fid.py, optional)
    qa_<tag>.csv                  any-of-pool ASR and mismatched-target control (query_attack.py, optional)

Rows are given as LABEL=TAG:VICTIM. Run from the project root:
    python scripts/summarize_runs.py --dir reports/p200 "FaceNet+IRSE50=p200base:IR152" "+ArcFace=p200arc:IR152"
"""
import argparse
import csv
import glob
import json
import os
import statistics

FID_KEY = "final_best_REEVALUATED.png"  # the attacked face, not the blended copy


def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def pct(hits, n):
    return 100.0 * hits / n


def main_metrics(rows, victim):
    """ASR (%) over all pairs (a failed pair counts as a miss) and mean PSNR/SSIM/queries over the successful ones."""
    ok = [r for r in rows if r["status"] == "Success"]
    if not ok:
        raise ValueError("no successful pair in the per-pair CSV")
    return {
        "n": len(rows),
        "asr": pct(sum(r["status"] == "Success" and r[f"pass_{victim}"] == "1" for r in rows), len(rows)),
        "psnr": statistics.mean(float(r["psnr"]) for r in ok),
        "ssim": statistics.mean(float(r["ssim"]) for r in ok),
        "queries": statistics.mean(float(r["victim_queries"]) for r in ok),
    }


def qa_metrics(rows):
    """Any-of-pool ASR and the control rate, both at the threshold query_attack.py recorded."""
    tau = float(rows[0]["tau"])
    return {
        "pool": pct(sum(int(r["n_passing"]) > 0 for r in rows), len(rows)),
        "control": pct(sum(float(r["control_best_cos"]) >= tau for r in rows), len(rows)),
    }


def fid_value(directory, tag):
    paths = sorted(glob.glob(os.path.join(directory, f"fid_{tag}*.json")))
    if not paths:
        return None
    with open(paths[0]) as f:
        runs = json.load(f)
    return next(iter(runs.values()))[FID_KEY]["fid_vs_source"]


def row_for(directory, label, tag, victim):
    m = main_metrics(read_csv(os.path.join(directory, f"per_pair_{tag}_ccs_eval.csv")), victim)
    qa_path = os.path.join(directory, f"qa_{tag}.csv")
    qa = qa_metrics(read_csv(qa_path)) if os.path.exists(qa_path) else None
    fid = fid_value(directory, tag)
    return [label, victim, str(m["n"]), f"{m['asr']:.1f}", f"{m['psnr']:.2f}", f"{m['ssim']:.3f}",
            "-" if fid is None else f"{fid:.1f}", f"{m['queries']:.0f}",
            "-" if qa is None else f"{qa['pool']:.1f}", "-" if qa is None else f"{qa['control']:.1f}"]


HEADER = ["Run", "Victim", "Pairs", "ASR (%)", "PSNR", "SSIM", "FID", "Queries", "Any of pool (%)", "Control (%)"]


def table(rows):
    lines = ["| " + " | ".join(HEADER) + " |", "|" + "---|" * len(HEADER)]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


def parse_spec(spec):
    label, _, rest = spec.partition("=")
    tag, _, victim = rest.partition(":")
    if not (label and tag and victim):
        raise argparse.ArgumentTypeError(f"expected LABEL=TAG:VICTIM, got {spec!r}")
    return label, tag, victim


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", type=parse_spec, metavar="LABEL=TAG:VICTIM")
    ap.add_argument("--dir", default=".", help="folder holding the per-pair, FID and query_attack files")
    args = ap.parse_args()
    print(table([row_for(args.dir, *spec) for spec in args.runs]))


if __name__ == "__main__":
    main()
