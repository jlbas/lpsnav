"""Run the authors' simulation loop (lpsnav/sim.py, run()) on the thesis' scenarios.

The authors' code is used as it is. This script only builds the configuration from the tracked
config.toml, splits the work into chunks (resumable, several processes) and wraps their Eval class
to save the metric row and the trajectories of every simulation.
"""
import argparse
import copy
import multiprocessing as mp
import os
import sys
import time

import numpy as np
import tomli

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.join(os.path.dirname(HERE), "lpsnav")
POLICIES = ["orca", "sfm", "social_momentum", "sa_cadrl", "ga3c_cadrl", "lpsnav"]
BASIC = ["swap", "t_junction", "pass", "split", "obtuse", "overtake"]
METRICS = ["extra_dist", "failure", "min_ttc", "min_dist", "legibility", "predictability"]


def make_config(args):
    from utils.config import load_config

    conf = load_config(os.path.join(PKG, "config", "config.toml"))
    conf["progress_bar"] = False
    # The tracked limit (10000) is too small for some seeds with nine agents
    conf["env"]["max_init_attempts"] = 1000000
    conf["animation"]["show_ani"] = False
    conf["scenario"]["policy"] = args.policies
    conf["scenario"]["human_model"] = args.human
    conf["scenario"]["predefined"].update(iters=args.iters, uniform_bnd=args.bnd)
    conf["scenario"]["predefined"]["configuration"] = args.basic
    conf["scenario"]["random"].update(iters=args.iters, number_of_agents=args.agents)
    conf["eval"].update(metrics=METRICS, tracked_metrics=[], show_tbl=False)
    for item in args.set:
        key, val = item.split("=", 1)
        *path, last = key.split(".")
        node = conf
        for p in path:
            node = node[p]
        node[last] = tomli.loads(f"value = {val}")["value"]
    return conf


def run_chunk(job):
    name, value, first, conf, s_confs, path = job
    os.chdir(PKG)
    import sim

    trajs = {}

    class RecordingEval(sim.Eval):
        def evaluate(self, i, env, fname):
            super().evaluate(i, env, fname)
            pol = s_confs[i]["policy"]
            key = f"{pol}__{s_confs[i]['iter']}"
            agents = list(env.agents.values())
            trajs[key + "__pos"] = np.stack([env.logs[a.id].pos for a in agents])
            trajs[key + "__vel"] = np.stack([env.logs[a.id].vel for a in agents])
            trajs[key + "__goal"] = np.stack([a.goal for a in agents])
            trajs[key + "__vmax"] = np.array([a.max_speed for a in agents])

        def get_summary(self, s_name):
            df = self.df.copy()
            df["scenario"] = value
            df["iter"] = [s["iter"] for s in s_confs]
            np.savez_compressed(path + ".npz", **trajs)
            df.to_csv(path + ".tmp", index=False)
            os.replace(path + ".tmp", path + ".csv")

    sim.Eval = RecordingEval
    t0 = time.time()
    sim.run(name, conf, s_confs)
    return f"{name} {value} iter {first}+: {len(s_confs)} runs in {time.time() - t0:.0f} s"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument("--bnd", type=float, default=0.5)
    parser.add_argument("--human", default="orca")
    parser.add_argument("--basic", nargs="*", default=BASIC)
    parser.add_argument("--agents", nargs="*", type=int, default=[3, 5, 7, 9])
    parser.add_argument("--policies", nargs="*", default=POLICIES)
    parser.add_argument("--chunk", type=int, default=5)
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--set", nargs="*", default=[], help="extra settings, TOML values without spaces, e.g. agent.lpsnav.lateral_space=[0.1,0.5]")
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    sys.path.insert(0, PKG)
    from utils.utils import format_scenarios

    conf = make_config(args)
    jobs = []
    for name, key, values in (("predefined", "configuration", args.basic), ("random", "number_of_agents", args.agents)):
        s_all = format_scenarios(name, conf) if values else []
        for v in values:
            for first in range(0, args.iters, args.chunk):
                sel = [dict(s, name=name) for s in s_all if s[key] == v and first <= s["iter"] < first + args.chunk]
                path = os.path.join(args.out, f"{name}_{v}_{first:03d}")
                if not os.path.exists(path + ".csv"):
                    jobs.append((name, v, first, copy.deepcopy(conf), sel, path))
    print(f"{len(jobs)} chunks to run")
    # One process per chunk: the GA3C policy opens a TensorFlow session per agent and never closes it
    with mp.get_context("spawn").Pool(args.jobs, maxtasksperchild=1) as pool:
        for msg in pool.imap_unordered(run_chunk, jobs):
            print(msg)
    print("[eval] all chunks done")


if __name__ == "__main__":
    main()
