"""Initial minimal predicted distance (MPD) of the basic scenarios, before any policy acts.

Fig. 4.6 of the thesis shows it at normalised time 0. It depends only on the random starts and
goals, so it tells which `uniform_bnd` and `long_dist` were used. No policy is run here.
"""
import os
import sys

import numpy as np

PKG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "lpsnav")


def main():
    sys.path.insert(0, PKG)
    from env.scenario_factory import get_init_configuration
    from utils.config import load_config

    conf = load_config(os.path.join(PKG, "config", "config.toml"))
    print("long_dist bnd | mean and sd of the initial MPD in m, 100 iterations")
    for long_dist in (5, 7):
        for bnd in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0):
            row = []
            for scen in ("swap", "t_junction", "obtuse", "overtake", "pass", "split"):
                s = dict(conf["scenario"]["predefined"], name="predefined", configuration=scen)
                s.update(uniform_bnd=bnd, long_dist=long_dist)
                vals = []
                for it in range(100):
                    p, g, v = get_init_configuration(s, conf["env"], conf["agent"], np.random.default_rng(it))
                    vel = v[:, None] * (g - p) / np.linalg.norm(g - p, axis=1)[:, None]
                    dp, dv = p[1:] - p[0], vel[1:] - vel[0]
                    cross = np.abs(dp[:, 0] * dv[:, 1] - dp[:, 1] * dv[:, 0]) / np.linalg.norm(dv, axis=1)
                    vals.append(cross.min())
                row.append(f"{scen} {np.mean(vals):.2f}+-{np.std(vals):.2f}")
            print(long_dist, bnd, "|", "  ".join(row))


if __name__ == "__main__":
    main()
