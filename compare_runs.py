"""Paired comparison of two configurations in a summary_log.csv, matched by seed.

    python3 compare_runs.py summary_log.csv --a planning_style=htn --b planning_style=hybrid --by comms_quality
    python3 compare_runs.py summary_log.csv --a type_prior=none --b type_prior=llm --by brief --metric num_rounds

--a / --b select rows by column values (several as key=value,key=value). Rows of the two sides are paired when
their seed and every --by column match; repeats of the same pairing key are averaged. For each group it prints
success rates, the mean paired difference of the metric (B - A) with a 95% confidence interval over pairs where
both runs succeeded, how many pairs were identical, and the means of the diagnostic columns that address the
known measurement issues.

Logs written before the header fix label six columns one place off (num_vision_obstacles came early); such files
are detected and read with the corrected labels.
"""
import argparse
import csv
import math
import statistics as st
import sys
from collections import defaultdict

DIAGNOSTICS = [
    ("first_round_distinct_targets", "distinct targets in round 0 (1 = one pack)"),
    ("redundant_assignment_rate", "drone-rounds beyond a target's need"),
    ("llm_influenced_decisions", "decisions with LLM input in the plan"),
    ("llm_change_rate", "share of those where the LLM changed the move"),
    ("node_unknown_rate", "node answers 'unknown' (or unparseable)"),
    ("node_cover_acc", "cover answers correct"),
    ("node_type_acc", "type answers correct"),
    ("type_prior_acc", "starting type estimates correct"),
    ("type_prior_coverage", "targets with a starting type estimate"),
]

# Two-sided 95% t critical values; beyond 30 degrees of freedom the normal value is close enough
_T95 = {1: 12.71, 2: 4.30, 3: 3.18, 4: 2.78, 5: 2.57, 6: 2.45, 7: 2.36, 8: 2.31, 9: 2.26, 10: 2.23, 12: 2.18,
        15: 2.13, 20: 2.09, 25: 2.06, 30: 2.04}


def t95(df):
    if df >= 30:
        return 1.96
    return _T95[max(k for k in _T95 if k <= df)]


def read_rows(path):
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    if not rows:
        sys.exit(f"{path} is empty")
    header = rows[0]
    if ("num_vision_obstacles" in header and "num_targets" in header and "invalid_json_rate" in header
            and header.index("num_vision_obstacles") == header.index("num_targets") + 1
            and header.index("invalid_json_rate") > header.index("num_vision_obstacles")):
        fixed = [h for h in header if h != "num_vision_obstacles"]
        fixed.insert(fixed.index("invalid_json_rate") + 1, "num_vision_obstacles")
        print(f"NOTE: {path} has the old misaligned header; reading it with corrected labels.\n")
        header = fixed
    return [dict(zip(header, r)) for r in rows[1:] if len(r) == len(header)]


def parse_selector(text):
    out = {}
    for part in text.split(","):
        if "=" not in part:
            sys.exit(f"selector {text!r}: use key=value[,key=value]")
        k, v = part.split("=", 1)
        out[k.strip()] = v.strip()
    return out


def matches(row, selector):
    return all(row.get(k, "") == v for k, v in selector.items())


def num(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def mean(values):
    values = [v for v in values if v is not None]
    return st.mean(values) if values else None


def fmt(v, digits=2):
    return "-" if v is None else f"{v:.{digits}f}"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("log", help="summary_log.csv")
    p.add_argument("--a", required=True, help="rows for side A, e.g. planning_style=htn")
    p.add_argument("--b", required=True, help="rows for side B, e.g. planning_style=hybrid")
    p.add_argument("--by", default="", help="comma-separated columns to group by (and pair within)")
    p.add_argument("--metric", default="num_rounds")
    args = p.parse_args()

    rows = read_rows(args.log)
    sel_a, sel_b = parse_selector(args.a), parse_selector(args.b)
    by = [c.strip() for c in args.by.split(",") if c.strip()]
    for col in by + [args.metric, "seed", "success"]:
        if rows and col not in rows[0]:
            sys.exit(f"column {col!r} is not in {args.log}")

    sides = {"A": defaultdict(list), "B": defaultdict(list)}
    unseeded = 0
    for r in rows:
        for name, sel in (("A", sel_a), ("B", sel_b)):
            if matches(r, sel):
                if r.get("seed", "") == "":
                    unseeded += 1
                    continue
                sides[name][(tuple(r.get(c, "") for c in by), r["seed"])].append(r)
    if unseeded:
        print(f"NOTE: {unseeded} selected rows have no seed and cannot be paired.\n")

    groups = sorted({k[0] for k in list(sides["A"]) + list(sides["B"])})
    if not groups:
        sys.exit("no rows match --a or --b")
    for group in groups:
        title = ", ".join(f"{c}={v}" for c, v in zip(by, group)) or "all rows"
        keys_a = {k for k in sides["A"] if k[0] == group}
        keys_b = {k for k in sides["B"] if k[0] == group}
        paired = sorted(keys_a & keys_b, key=lambda k: num(k[1]) if num(k[1]) is not None else k[1])

        def success(runs):
            return mean([1.0 if r["success"] == "True" else 0.0 for r in runs])

        diffs, identical, both_ok = [], 0, 0
        for k in paired:
            ra, rb = sides["A"][k], sides["B"][k]
            if success(ra) < 1 or success(rb) < 1:
                continue
            both_ok += 1
            va, vb = mean([num(r[args.metric]) for r in ra]), mean([num(r[args.metric]) for r in rb])
            if va is None or vb is None:
                continue
            diffs.append(vb - va)
            identical += vb == va

        print(f"=== {title}")
        runs_a = [r for k in keys_a for r in sides["A"][k]]
        runs_b = [r for k in keys_b for r in sides["B"][k]]
        print(f"  seeds: A {len(keys_a)}, B {len(keys_b)}, paired {len(paired)}, both succeeded {both_ok}")
        print(f"  success rate: A {fmt(success(runs_a))}, B {fmt(success(runs_b))}")
        if diffs:
            d = st.mean(diffs)
            if len(diffs) > 1:
                half = t95(len(diffs) - 1) * st.stdev(diffs) / math.sqrt(len(diffs))
                verdict = "within noise" if abs(d) <= half else ("B lower" if d < 0 else "B higher")
                ci = f" ± {half:.2f} (95% CI) -> {verdict}"
            else:
                ci = " (one pair, no interval)"
            print(f"  {args.metric}: B - A = {d:+.2f}{ci}; identical in {identical} of {len(diffs)} pairs")
        print(f"  {'diagnostic':32s} {'A':>9s} {'B':>9s}")
        for col, meaning in DIAGNOSTICS:
            if rows and col in rows[0]:
                ma, mb = mean([num(r[col]) for r in runs_a]), mean([num(r[col]) for r in runs_b])
                if ma is not None or mb is not None:
                    print(f"  {col:32s} {fmt(ma, 3):>9s} {fmt(mb, 3):>9s}   {meaning}")
        print()


if __name__ == "__main__":
    main()
