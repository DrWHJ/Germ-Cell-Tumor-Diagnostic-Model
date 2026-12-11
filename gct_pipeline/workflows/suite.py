import argparse
from pathlib import Path
import subprocess
import sys

from gct_pipeline.paths import environment


if __name__ == "__main__":
    p = argparse.ArgumentParser(fromfile_prefix_chars="@")
    p.add_argument("manifest", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--scale", required=True, type=float)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--width", type=float)
    g.add_argument("--bins", type=int)
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--model", default="study")
    p.add_argument("--feature-selection-scope", choices=("development", "fold"), default="development")
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)

    def run(script, *args):
        subprocess.run(
            [sys.executable, "-m", script, *map(str, args)], check=True, env=environment()
        )

    for task in ("primary", "subtype"):
        args = []
        for key in ("CL", "A-RA", "M-RA", "A-DL", "M-DL", "A-FU", "M-FU"):
            branch = key.split("-")[-1]
            folder = a.output / task / key
            run(
                "gct_pipeline.modeling.study",
                a.manifest,
                folder,
                "--task",
                task,
                "--branch",
                branch,
                "--source",
                "manual" if key.startswith("M-") else "auto",
                "--scale",
                a.scale,
                "--width" if a.bins is None else "--bins",
                a.width if a.bins is None else a.bins,
                "--jobs",
                a.jobs,
                "--model",
                a.model,
                "--feature-selection-scope",
                a.feature_selection_scope,
                "--network-cache",
                a.output / "networks",
            )
            args.extend(["--" + key, folder / "predictions.csv"])
        run("gct_pipeline.evaluation.compare", a.output / task / "paired.csv", *args)
