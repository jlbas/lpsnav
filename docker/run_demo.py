"""Short demo: all six policies on a few of the thesis' scenarios, then a trajectory check."""
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    sys.path.insert(0, HERE)
    from analyse import POL, load

    out = os.environ.get("DEMO_OUT") or tempfile.mkdtemp()
    cmd = [sys.executable, os.path.join(HERE, "run_eval.py"), "--out", out, "--iters", "5"]
    subprocess.run(cmd + ["--basic", "swap", "pass", "--agents", "5"], check=True)
    subprocess.run([sys.executable, os.path.join(HERE, "analyse.py"), out], check=True)
    df = load(out)
    lps = df[df.policy == "lpsnav"]
    same = (df.mind - df.min_dist).abs().max() < 1e-6 and (df.fail == df.failure).all()
    checks = {
        f"all runs finished ({len(df)} of {15 * len(POL)})": len(df) == 15 * len(POL),
        "minimum distance and failures equal eval.py": bool(same),
        f"LPSNav failures: {int(lps.fail.sum())} (needed: 0)": lps.fail.sum() == 0,
        f"LPSNav collisions: {int(lps.swept_collision.sum())} (needed: 0)": lps.swept_collision.sum() == 0,
    }
    for text, passed in checks.items():
        print(f"[demo] {'ok  ' if passed else 'FAIL'} {text}")
    good = all(checks.values())
    print(f"[demo] RESULT: {'PASS' if good else 'FAIL'}")
    sys.exit(0 if good else 1)


if __name__ == "__main__":
    main()
