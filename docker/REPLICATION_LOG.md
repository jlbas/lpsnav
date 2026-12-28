---
venue: ICRA
year: 2023
repo: jlbas__LPSNav
url: https://github.com/jlbas/LPSNav
commit: 83a7fd1
paper: On Legible and Predictable Robot Navigation in Multi-Agent Environments
languages: Python
ros: none
upstream_docker: none
replication_files: Dockerfile, docker/ (run_demo.py, run_eval.py, analyse.py, calibrate_bnd.py, criterion.txt, thesis_table41.toml)
base_image: python:3.10.18-slim-bookworm
gpu_required: "no"
data: bundled (CADRL and GA3C weights); scenarios are generated from seeds
demo: all six policies on 5 swap, 5 pass and 5 random five-agent scenarios (90 runs), with metrics recomputed from the trajectories
run_command: "docker build -t osrr/jlbas__lpsnav:demo . && docker run --rm --init --network none osrr/jlbas__lpsnav:demo"
result: partial
result_detail: "Full evaluation (6000 runs) against the author's thesis, not the closed paper: LPSNav has 0 collisions in 400 random scenarios but 2 timeouts (thesis: 0 failures); Fig. 4.7 67/72 values and 24/24 failure rates within tolerance; Table 4.1 only 15/24; significance decisions 21/30 and 22/30 (24 needed)"
fixes: uniform_bnd 0.5 instead of the tracked 0 (from the git history and Fig. 4.6); max_init_attempts raised for nine agents; Python-RVO2 submodule fetched at its commit; package versions of December 2022 pinned
image_size: 1.58 GB
build_minutes: 3.5
work_minutes: 85
date: "2026-12-28"
---

## Summary
LPSNav is a local planner that picks motion primitives by legibility and predictability. The repository is a 2D simulator with
LPSNav and five baselines. All six policies run with the released code and weights (no training).

**The targets come from the first author's open thesis with the same title (https://hdl.handle.net/10012/18929, section 4.4),
not from the ICRA paper (10.1109/ICRA48891.2023.10160572), which is closed and was not read.**

The multi-agent results (Fig. 4.7) are reproduced well, and LPSNav never collides. The two-agent table is reproduced for ORCA and
SFM, but not for LPSNav and Social Momentum (SM) with the released settings. Result: `partial`, by a criterion written before the
scored runs. Other settings that do give these two rows were found later, see "Test of this branch".

## Repository
`lpsnav/sim.py` runs the scenarios set in `config/config.toml`; `utils/eval.py` computes the metrics. There are no tests and no
evaluation configuration: the tracked file has 1 or 3 iterations and `uniform_bnd = 0`, which gives 100 identical basic scenarios.

## Steps
1. Image with Python 3.10 and versions of December 2022; Python-RVO2 built at the submodule's commit c2c46ba.
2. Settings. The thesis does not give the randomisation of the basic scenarios. `config.toml` had `uniform_bnd = 0.5` and 100
   iterations until commit e0461af (2022-12-20). `calibrate_bnd.py`, which runs no policy, confirms it: only 0.5 gives the initial
   predicted distance of Fig. 4.6 (swap 0.26, t-junction 0.30, obtuse 0.26, overtake 0.26, pass 1.16 m).
   Other agents use ORCA ("attentive"). Everything else is as tracked.
3. `docker/criterion.txt` was written, then `run_eval.py` called the authors' `sim.run()` for 6 basic scenarios and 3, 5, 7, 9
   random agents, 100 iterations, six policies. It only wraps `Eval` to save trajectories.
4. Nine agents stopped with `AttemptsExceededError: Couldn't create feasible configuration within 10000 attempts`. The limit was
   raised to 1000000 (this does not change the seeds that were already feasible). Noted in the criterion file after the first results.
5. `analyse.py` recomputes distances, failures, collisions (also between time steps) and time-to-collision (TTC) from the
   trajectories. Failures, minimum distance and TTC equal `eval.py`. The extra distance is up to 0.09 m shorter, because `eval.py`
   counts one step after the arrival. Legibility and predictability scores are the authors' code.
6. Addition: the thesis text gives a_P = 0.5 and t_s = 2 s; the config has 0.05 and 5 s. Both were tried (below).

## Result
| Criterion | Needed | Observed | |
|---|---|---|---|
| A. LPSNav, 400 random scenarios | 0 failures, 0 collisions | 0 collisions, **2 failures** (timeouts) | no |
| B. Table 4.1 within 0.05 m | 20/24 | 15/24 | no |
| C. Fig. 4.7 bars; failure rates within 2 points | 54/72; 20/24 | 67/72; 24/24 | yes |
| D. Significance decisions, Tables 4.2 / 4.3 | 24/30 each | 21/30, 22/30 | no |

Table 4.1, here / thesis (m):

| Policy | Extra, swap | Extra, pass | Min. distance, swap | Min. distance, pass |
|---|---|---|---|---|
| ORCA | 0.04 / 0.04 | 0.03 / 0.03 | 0.06 / 0.06 | 0.66 / 0.66 |
| SFM | 0.31 / 0.32 | 0.05 / 0.05 | 0.44 / 0.45 | 0.80 / 0.80 |
| SM | 0.15 / 0.22 | 0.09 / 0.13 | 0.26 / 0.35 | 0.96 / 1.08 |
| CADRL | 0.23 / 0.23 | 0.06 / 0.04 | 0.21 / 0.29 | 0.85 / 0.67 |
| GA3C | 0.24 / 0.23 | 0.04 / 0.07 | 0.28 / 0.22 | 0.67 / 0.85 |
| LPSNav | 0.16 / 0.25 | 0.03 / 0.03 | 0.20 / 0.46 | 0.67 / 0.72 |

- ORCA and SFM agree within 0.01 m, so the scenarios are very probably the same as the thesis'.
- The CADRL and GA3C values match much better if the two rows of the thesis table are exchanged. This looks like a labelling
  error in the table, but it was noticed after the results and is not proven. With the exchange, B would be 19/24, still below 20.
- LPSNav and SM keep less distance than in the thesis. LPSNav's 0.20 m in swap against 0.46 m is the largest gap.

LPSNav in the random scenarios, here / thesis (bars read by eye):

| Agents | Extra distance (m) | Failures (%) | Min. TTC (s) | Min. distance (m) |
|---|---|---|---|---|
| 3 | 0.05 / 0.10 | 1 / 0 | 7.8 / 7.9 | 1.25 / 1.20 |
| 5 | 0.11 / 0.14 | 0 / 0 | 6.3 / 6.1 | 0.73 / 0.67 |
| 7 | 0.30 / 0.24 | 0 / 0 | 4.4 / 4.35 | 0.48 / 0.45 |
| 9 | 0.27 / 0.34 | 1 / 0 | 3.6 / 3.35 | 0.45 / 0.43 |

- Both LPSNav failures (n = 3 seed 99, n = 9 seed 14) are timeouts: the robot passes 0.109 m and 0.145 m from the goal (tolerance
  0.10 m) and then circles around it until the limit of 30 s. (An earlier version of this log named the seeds 95 and 10. These are
  the first seeds of the files where the two runs are stored.)
- Collisions of the others in the 400 scenarios: GA3C 15, SM 5, SFM 2, ORCA 2, CADRL 1.
- The orderings hold: ORCA has the smallest minimum distance (for 3 and 9 agents by less than 0.01 m), and LPSNav is second to ORCA
  in minimum TTC for every n.
- "ORCA is the most goal-efficient" holds here for 3 and 7 agents. For 5 agents all but SFM are shorter (SM 0.10, LPSNav 0.11, ORCA
  0.16 m), and for 9 GA3C is equal. In the thesis' own figure GA3C is below ORCA for 5, 7 and 9 agents.

Addition with the thesis' a_P and t_s: Table 4.2 rises to 26/30, but Table 4.3 falls to 16/30, LPSNav's extra distance in swap
becomes 0.46 m (thesis 0.25) and LPSNav collides twice with nine agents. These values with the released code do not give the
thesis' results either. The label does not use this addition.

Default demo: `[demo] 90 runs, LPSNav: 0 failures, 0 collisions` / `[demo] RESULT: PASS` (47 s).

## How to reproduce
```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/jlbas__LPSNav.git
cd jlbas__LPSNav
docker build -t osrr/jlbas__lpsnav:demo .
docker run --rm --init --network none osrr/jlbas__lpsnav:demo          # demo, about 1 minute
mkdir -p out                                                           # full evaluation, about 1 hour with 2 processes
docker run --rm --init --network none --user "$(id -u):$(id -g)" -v "$PWD/out:/out" \
  osrr/jlbas__lpsnav:demo python /app/docker/run_eval.py --out /out
docker run --rm --network none --user "$(id -u):$(id -g)" -v "$PWD/out:/out" osrr/jlbas__lpsnav:demo python /app/docker/analyse.py /out
```
Addition: `run_eval.py --out /out2 --set agent.lpsnav.predictability_tol=0.5 agent.lpsnav.receding_horiz=2`.

## Limitations / notes
- The paper's own numbers may differ from the thesis'.
- The search for the parameters behind the thesis' LPSNav and SM rows is described in "Test of this branch".
- The thesis does not say if the U test is one- or two-sided; two-sided was used. The circle scenarios (Fig. 4.5) were not run.
- Run times were measured on a shared machine (load 5 to 6) and are not a result.

## Reviewer note (2026-12-28)
From the saved trajectories of swap, pass and the random scenarios, smallest distances, collisions and timeouts were computed again with separate code; they agree (LPSNav: no collision, 2 timeouts in 400). The minimum distance is taken over the whole run, also after the robot has arrived, as `eval.py` does; the extra distance stops at the arrival.

## Test of this branch
Made on a second computer (2 CPU cores, no GPU, 2026-12-28), from the same upstream commit.

**The full evaluation was repeated once** (6000 runs, 25 minutes). All counts are the same as above: Table 4.1 15/24, Fig. 4.7 67/72 and
24/24, Tables 4.2 / 4.3 21/30 and 22/30, LPSNav 0 collisions and 2 timeouts in the 400 random scenarios.

**Which settings give the LPSNav and SM rows of Table 4.1?** The history of `config.toml` and the text of the thesis (24 November 2022)
were searched. The list of versions was written before each round; each version ran the 100 swap and 100 pass scenarios with the
released code (except L6). "Agrees" means that all four values are within 0.05 m. In all, 13 versions of LPSNav and 9 of SM were run:

| Version | Extra, swap | Extra, pass | Min. distance, swap | Min. distance, pass | Agrees |
|---|---|---|---|---|---|
| **LPSNav, thesis** | 0.25 | 0.03 | 0.46 | 0.72 | |
| L0 released | 0.16 | 0.03 | 0.20 | 0.67 | no |
| L1 a_P 0.5, t_s 2 s (thesis text) | 0.46 | 0.18 | 0.34 | 0.99 | no |
| L2 both spaces [0.1, 0.4], from r_C in the thesis text | 0.22 | 0.03 | 0.36 | 0.70 | no |
| L3 L1 and L2 | 0.42 | 0.15 | 0.41 | 0.94 | no |
| L4 as L3, spaces [-0.15, 0.15] | 0.49 | 0.19 | 0.35 | 1.00 | no |
| L5 `[agent]` and LPSNav settings of commit 2ba6a6c (2022-12-07) | 0.28 | 0.04 | 0.45 | 0.73 | yes |
| L6 `lpsnav.py` and its settings at commit 0c6085a (2022-12-05) | 0.30 | 0.03 | 0.31 | 0.68 | no |
| L7 only the LPSNav settings of 2ba6a6c | 0.28 | 0.04 | 0.45 | 0.75 | yes |
| L8 as L7, a_L -0.02 | 0.28 | 0.03 | 0.45 | 0.72 | yes |
| **L9 released, only the two spaces of 2ba6a6c** | 0.27 | 0.03 | 0.45 | 0.72 | yes |
| L10 L9 with a_P 0.5 | 0.41 | 0.10 | 0.48 | 0.88 | no |
| L11 L9 with t_s 2 s | 0.28 | 0.03 | 0.45 | 0.72 | yes |
| L12 L9 with a_P 0.5 and t_s 2 s | 0.42 | 0.13 | 0.48 | 0.92 | no |
| **SM, thesis** | 0.22 | 0.13 | 0.35 | 1.08 | |
| S0 released, weight 0.005 | 0.15 | 0.09 | 0.26 | 0.96 | no |
| S1 SM settings of 2ba6a6c | 0.15 | 0.09 | 0.26 | 0.96 | no |
| S2 as S1, weight 0.16 (until 2022-12-05) | 1.84 | 1.29 | 1.79 | 2.32 | no |
| S3 released, weight 0.16 | 1.84 | 1.29 | 1.79 | 2.32 | no |
| S4 `[agent]` and SM settings of 2ba6a6c | 0.15 | 0.08 | 0.26 | 0.96 | no |
| **S5 released, weight 0.0075** | 0.23 | 0.14 | 0.35 | 1.08 | yes |
| S6, S7, S8 weight 0.01, 0.015, 0.02 | 0.32 to 0.69 | 0.20 to 0.43 | 0.47 to 0.87 | 1.18 to 1.49 | no |

- L9 is `longitudinal_space = [0.1, 0.8]` and `lateral_space = [0.1, 0.5]`, the tracked values until commit e0461af (2022-12-20).
- The SM weight 0.0075 is a fit to the thesis' values. It is not in the history.
- a_P = 0.5 does not fit in any version, a_P = 0.05 does. The table does not tell if t_s was 2 or 5 s.

**With L9 and S5 in all 10 scenarios** (the other four policies as above), against the same limits. The settings were chosen with
Table 4.1 only, so Tables 4.2 and 4.3 and Fig. 4.7 are an independent check. This addition does not change the label.

| Criterion | Needed | Released settings | L9 and S5 |
|---|---|---|---|
| A. LPSNav, 400 random scenarios | 0 failures, 0 collisions | 2 timeouts, 0 collisions | 3 timeouts, **2 collisions** |
| B. Table 4.1 within 0.05 m | 20/24 | 15/24 | 20/24 |
| C. Fig. 4.7 bars; failure rates | 54/72; 20/24 | 67/72; 24/24 | 66/72; 24/24 |
| D. Significance decisions, Tables 4.2 / 4.3 | 24/30 each | 21/30, 22/30 | 29/30, 28/30 |

- The four values of Table 4.1 that still differ are in the CADRL and GA3C rows. If the two rows are exchanged, all 24 values agree
  within 0.02 m. The text of the thesis supports an exchange: for the pass scenario it says that GA3C-CADRL has a small extra
  distance and that SA-CADRL increases the predicted distance, but in the table GA3C has 0.07 / 0.85 m and CADRL 0.04 / 0.67 m.
- The two collisions of LPSNav are n = 5 seed 92 and n = 9 seed 15. So these settings do not give the thesis' "collision free".
- Fig. 4.7 fits a little better without the rule that drops a scenario for all policies when one fails: the mean difference in the
  minimum distance is 0.011 m instead of 0.037 m (released settings).

**The same table with the authors' own `sim.py` and `eval.py`**, `docker/thesis_table41.toml`, 1200 runs in 3 to 5 minutes: the
minimum distances are the same as with `run_eval.py`, and the extra distances up to 0.02 m longer (one step after the arrival).

**Nine agents.** `sim.py` stops with `AttemptsExceededError` with the tracked `max_init_attempts = 10000`. Seeds 3, 8, 29, 48, 78 and 79
need more, at most 23366 attempts. With 100000, 100 runs with nine agents finish (tested with ORCA).

**Timeouts.** In both runs the robot moves at full speed around the goal at 0.2 to 0.4 m until the end. With L9 the same happens for
n = 3 seed 99, n = 5 seed 10 and n = 9 seed 14.

**Licences.** LPSNav is MIT, Python-RVO2 is Apache 2.0. The CADRL and GA3C-CADRL weight files are identical (same git hashes) to files in
https://github.com/mit-acl/gym-collision-avoidance (MIT). The image keeps the three licence texts in `/app/licenses`.

**Changes to the scripts after the first replication**: `run_demo.py` prints each check (the checks are the same), `run_eval.py --set` takes
TOML values so that lists can be given, `thesis_table41.toml` and the licence texts were added.

**Final test**, image built without cache from a fresh clone of this branch: the default demo ends with
`[demo] RESULT: PASS` (90 runs, 25 s), and `thesis_table41.toml` gives for LPSNav 0.28 / 0.05 m extra distance and 0.45 / 0.72 m minimum
distance (`eval.py`, swap / pass), the same as before.
