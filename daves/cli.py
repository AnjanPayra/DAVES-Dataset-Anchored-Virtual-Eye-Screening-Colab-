"""One command for the whole pipeline:  python -m daves.cli all --data data/alldata.json"""
import argparse
import subprocess
import sys

STEPS = {
    "replay": lambda a: ["-m", "daves.replay_uwhvf", "--data", a.data, "--per-class", "100", "--seed", "1", "--outdir", a.outdir],
    "experiments": lambda a: ["-m", "daves.replay_experiments", "--data", a.data, "--per-class", "60", "--out", f"{a.outdir}/experiments.csv"],
    "stats": lambda a: ["-m", "daves.technical_stats", "--outdir", a.outdir],
    "benchmark": lambda a: ["-m", "daves.benchmark", "--data", a.data, "--per-class", "100", "--out", f"{a.outdir}/benchmark_eyes.csv"],
    "benchmark_stats": lambda a: ["-m", "daves.benchmark_stats", "--outdir", a.outdir],
    "illustrations": lambda a: ["-m", "daves.illustrations", "--data", a.data, "--outdir", a.outdir],
    "dataset_figures": lambda a: ["-m", "daves.dataset_figures", "--data", a.data, "--outdir", a.outdir],
    "output_figures": lambda a: ["-m", "daves.output_figures", "--data", a.data, "--outdir", a.outdir],
    "plots": lambda a: ["-m", "daves.plots", "--outdir", a.outdir],
    "synthetic": lambda a: ["-m", "daves.synthetic_validation", "--repeats", "20", "--out", f"{a.outdir}/synthetic_validation.csv"],
}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("step", choices=["all", *STEPS])
    ap.add_argument("--data", default="data/alldata.json")
    ap.add_argument("--outdir", default="results")
    a = ap.parse_args()
    for name in (STEPS if a.step == "all" else [a.step]):
        print(f"== {name}", flush=True)
        subprocess.run([sys.executable, *STEPS[name](a)], check=True)


if __name__ == "__main__":
    main()
