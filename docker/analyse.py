"""Score the runs of run_eval.py against section 4.4 of the thesis (hdl.handle.net/10012/18929).

Distances, failures, collisions and time-to-collision are recomputed here from the saved
trajectories, without the authors' eval.py; its values are only used for a cross-check.
Legibility and predictability are the authors' scores (eval.py); the U test is scipy's.
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

DT, RADIUS, TOL, SAT = 0.05, 0.25, 0.1, 10.0
POL = ["orca", "sfm", "social_momentum", "sa_cadrl", "ga3c_cadrl", "lpsnav"]
BASIC = ["swap", "t_junction", "pass", "split", "obtuse", "overtake"]
# Table 4.1: policy order as in POL
TAB_41 = {
    ("extra", "swap"): [0.04, 0.32, 0.22, 0.23, 0.23, 0.25],
    ("extra", "pass"): [0.03, 0.05, 0.13, 0.04, 0.07, 0.03],
    ("mind", "swap"): [0.06, 0.45, 0.35, 0.29, 0.22, 0.46],
    ("mind", "pass"): [0.66, 0.80, 1.08, 0.67, 0.85, 0.72],
}
# Tables 4.2 and 4.3: p-values, rows as in POL without lpsnav, columns as in BASIC
TAB_42 = [[0, 0, .60, .99, 0, 0], [0, .01, .97, .96, 0, .03], [.02, .01, 0, .96, .64, 0],
          [0, .55, 0, .78, 0, 0], [0, 0, .24, .46, 0, 0]]
TAB_43 = [[0, 0, .30, .63, 0, .77], [0, 0, 0, 0, 0, 0], [.23, .14, 0, .84, .32, 0],
          [0, .02, 0, 0, 0, 0], [.51, 0, .24, 0, .31, .07]]
# Fig. 4.7, read from the bars by eye (about +-0.02 m, +-0.1 s)
FIG_47 = {
    "extra": {3: [.06, .13, .11, .15, .11, .10], 5: [.16, .35, .18, .165, .14, .14],
              7: [.185, .48, .365, .24, .16, .235], 9: [.20, .67, .375, .30, .17, .335]},
    "fail": {3: [0, 0, 2, 0, 2, 0], 5: [0, 1, 1, 0, 4, 0], 7: [1, 3, 2, 0, 1, 0], 9: [0, 0, 1, 0, 3, 0]},
    "ttc": {3: [7.9, 6.5, 7.35, 6.9, 6.85, 7.9], 5: [6.3, 4.5, 5.85, 5.85, 4.7, 6.1],
            7: [4.45, 3.0, 4.15, 3.9, 3.6, 4.35], 9: [3.55, 2.1, 3.3, 3.3, 2.65, 3.35]},
    "mind": {3: [1.17, 1.19, 1.285, 1.20, 1.21, 1.20], 5: [.625, .65, .735, .68, .64, .67],
             7: [.395, .445, .48, .47, .425, .445], 9: [.38, .38, .445, .43, .395, .425]},
}


def measure(pos, vel, goal):
    """Metrics of the ego agent (index 0); pos and vel have the shape (agents, steps, 2)."""
    ego = pos[0]
    at_goal = np.linalg.norm(ego - goal[0], axis=1) <= TOL
    reached = bool(at_goal.any())
    end = int(at_goal.argmax()) if reached else len(ego) - 1
    straight = max(0.0, np.linalg.norm(goal[0] - ego[0]) - TOL)
    extra = np.linalg.norm(np.diff(ego[: end + 1], axis=0), axis=1).sum() - straight
    rel = pos[1:] - ego
    gap = np.linalg.norm(rel, axis=2) - 2 * RADIUS
    # Closest approach inside every time step, with linear motion between the samples
    a, d = rel[:, :-1], np.diff(rel, axis=1)
    dd = (d ** 2).sum(2)
    s = np.clip(-(a * d).sum(2) / np.where(dd > 0, dd, 1), 0, 1)
    swept = np.linalg.norm(a + s[..., None] * d, axis=2) - 2 * RADIUS
    # Time to collision of two discs with constant velocities
    w = vel[1:] - vel[0]
    qa, qb, qc = (w ** 2).sum(2), (rel * w).sum(2), (rel ** 2).sum(2) - (2 * RADIUS) ** 2
    disc = qb ** 2 - qa * qc
    hit = (disc >= 0) & (qb < 0) & (qa > 0)
    ttc = np.where(hit, (-qb - np.sqrt(np.maximum(disc, 0))) / np.where(qa > 0, qa, 1), SAT)
    ttc = np.where(qc <= 0, 0, np.minimum(ttc, SAT))
    return {
        "fail": 0 if reached else 1, "extra": extra if reached else np.nan, "mind": gap.min(),
        "mind_to_goal": gap[:, : end + 1].min(), "ttc": ttc.min(),
        "collision": int(gap.min() <= 0), "swept_collision": int(swept.min() <= 0),
        "timeout": int(not reached and gap.min() > 0),
    }


def load(folder):
    rows = []
    for csv in sorted(glob.glob(os.path.join(folder, "*.csv"))):
        if os.path.basename(csv).split("_")[0] not in ("predefined", "random"):
            continue
        df = pd.read_csv(csv)
        with np.load(csv[:-4] + ".npz") as z:
            for r in df.to_dict("records"):
                k = f"{r['policy']}__{r['iter']}__"
                rows.append({**r, "scenario": str(r["scenario"]), **measure(z[k + "pos"], z[k + "vel"], z[k + "goal"])})
    return pd.DataFrame(rows)


def valid_only(df):
    """The authors' only_valid rule: drop a configuration for all policies if one of them failed."""
    bad = df.groupby(["scenario", "iter"])["fail"].transform("max") > 0
    return df[~bad]


def table(df, col):
    return [df[df.policy == p][col].mean() for p in POL]


def fmt(vals, nd=2):
    return " ".join(f"{v:7.{nd}f}" for v in vals)


def count_targets(df, val, extra):
    """Number of targets within the tolerances of criterion.txt; `extra` is the extra distance column."""
    b = [abs(m - r) <= 0.05 for (col, scen), ref in TAB_41.items() if scen in set(df.scenario)
         for m, r in zip(table(val[val.scenario == scen], extra if col == "extra" else col), ref)]
    tol = {"extra": 0.05, "ttc": 0.5, "mind": 0.07, "fail": 0.02}
    c = {k: [] for k in tol}
    for col, refs in FIG_47.items():
        for n, ref in refs.items():
            d = (df if col == "fail" else val)
            d = d[d.scenario == str(n)]
            if not d.empty:
                mine = table(d, extra if col == "extra" else col)
                scale = 100 if col == "fail" else 1
                c[col] += [abs(m - r / scale) <= tol[col] + 1e-9 for m, r in zip(mine, ref)]
    print(f"within tolerance, {extra}: Table 4.1 {sum(b)}/{len(b)}; Fig. 4.7 "
          + ", ".join(f"{k} {sum(v)}/{len(v)}" for k, v in c.items()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder")
    args = parser.parse_args()
    df = load(args.folder)
    ok = df[df.fail == 0]
    print(f"{len(df)} runs; largest difference to eval.py: extra {(ok.extra - ok.extra_dist).abs().max():.1e} m, "
          f"min distance {(df.mind - df.min_dist).abs().max():.1e} m, TTC {(df.ttc - df.min_ttc).abs().max():.1e} s, "
          f"failures {int((df.fail != df.failure).sum())}")
    print("policies:", " ".join(POL))
    val = valid_only(df)
    for (col, scen), ref in TAB_41.items():
        if scen in set(df.scenario):
            mine = table(val[val.scenario == scen], col)
            print(f"T4.1 {col:5s} {scen:4s} here   {fmt(mine)}\n                thesis {fmt(ref)}")
    for name, col, ref in (("T4.2", "legibility", TAB_42), ("T4.3", "predictability", TAB_43)):
        agree = total = 0
        for j, scen in enumerate(BASIC):
            d = val[val.scenario == scen]
            if d.empty:
                continue
            lps = d[d.policy == "lpsnav"][col].dropna()
            ps = []
            for i, p in enumerate(POL[:-1]):
                ps.append(mannwhitneyu(lps, d[d.policy == p][col].dropna(), alternative="two-sided").pvalue)
                agree += (ps[-1] < 0.05) == (ref[i][j] < 0.05)
                total += 1
            print(f"{name} {scen:10s} mean {fmt(table(d, col), 3)} | p {fmt(ps)} | thesis p {fmt([r[j] for r in ref])}")
        if total:
            print(f"{name} significance decision agrees in {agree}/{total}")
    for col in ("extra", "fail", "ttc", "mind"):
        for n, ref in FIG_47[col].items():
            d = df if col == "fail" else val
            d = d[d.scenario == str(n)]
            if not d.empty:
                mine = np.array(table(d, col)) * (100 if col == "fail" else 1)
                print(f"F4.7 {col:5s} n={n} here   {fmt(mine)}\n               thesis {fmt(ref)}")
    print("extra distance as computed by eval.py (one step longer):")
    for scen in df.scenario.unique():
        print(f"  {scen:10s} {fmt(table(val[val.scenario == scen], 'extra_dist'))}")
    count_targets(df, val, "extra")
    count_targets(df, val, "extra_dist")
    print("Failures and contacts per scenario (all runs):")
    cnt = df.groupby(["scenario", "policy"])[["fail", "collision", "swept_collision", "timeout"]].sum()
    print(cnt[cnt.sum(axis=1) > 0].to_string())
    print("valid configurations:", {s: int(g.iter.nunique()) for s, g in val.groupby("scenario")})
    df.to_csv(os.path.join(args.folder, "all_runs.csv"), index=False)


if __name__ == "__main__":
    main()
