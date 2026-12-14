"""Rebuild the numerical tables from the packaged data on a CPU."""

from pathlib import Path
import argparse
import os
import json
import sys
import subprocess

root = Path(__file__).resolve().parent


def run(folder: Path, short: bool) -> None:
    folder = folder.resolve()
    folder.mkdir(parents=True, exist_ok=False)
    env = os.environ.copy()
    env.update(
        CML_OUT=str(folder), OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1"
    )
    for name in (
        "archived_scores",
        "figure_values",
        "reviewer_checks",
        "score_decomposition",
        "panel_checks",
    ):
        cmd = [sys.executable, "-B", "-X", "utf8", str(root / f"{name}.py")]
        if name == "panel_checks":
            cmd.append(str(folder / "diagnostics"))
            subprocess.run(cmd, env=env, cwd=root, check=True)
        else:
            j = subprocess.run(cmd, env=env, cwd=root, stdout=subprocess.PIPE, check=True)
            result = json.loads(j.stdout.decode("utf8"))
            (folder / f"{name}.json").write_text(json.dumps(result, indent=2), encoding="utf8")
        print(name, "complete", flush=True)
    if short:
        return
    for name in (
        "score_panels",
        "name_students",
        "baselines",
        "outcomes",
        "extra_intervals",
        "split_sensitivity",
        "token_bridge",
        "coverage_checks",
    ):
        subprocess.run(
            [sys.executable, "-B", "-X", "utf8", str(root / f"{name}.py")],
            env=env,
            cwd=root,
            check=True,
        )
    print("All tables are in", folder, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Use a new output directory")
    parser.add_argument(
        "--original-only", action="store_true", help="Check the original GSM8K and MATH scores only"
    )
    args = parser.parse_args()
    run(args.output, args.original_only)
