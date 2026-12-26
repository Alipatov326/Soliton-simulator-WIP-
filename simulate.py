"""Run KdV experiments and export a standalone browser viewer or numerical data."""
import argparse
import base64
import csv
from dataclasses import asdict
import json
from pathlib import Path
import tempfile
import webbrowser

from kdv import CASES, Config, simulate


ASSETS = Path(__file__).resolve().parent / "viewer"


def encode(field):
    """Encode doubles explicitly in little-endian order for the viewer."""
    return base64.b64encode(field.astype("<f8", copy=False).tobytes()).decode("ascii")


def payload(run):
    error = run.error
    return {
        "case": run.case,
        "config": asdict(run.config),
        "step": run.config.step_size,
        "u": encode(run.u),
        "reference": encode(run.reference) if run.reference is not None else None,
        "times": run.times.tolist(),
        "mass": run.mass.tolist(),
        "norm": run.squared_norm.tolist(),
        "error": error.tolist() if error is not None else None,
        "min": float(run.u.min()),
        "max": float(run.u.max()),
    }


def write_html(runs, destination):
    def read(name):
        return (ASSETS / name).read_text(encoding="utf-8")

    page = read("index.html").replace("/* STYLE */", read("style.css"))
    page = page.replace("/* VIEWER */", read("app.js"))
    data = json.dumps([payload(r) for r in runs], allow_nan=False, separators=(",", ":"))
    page = page.replace("/* RUNS */", data.replace("<", "\\u003c"))
    Path(destination).write_text(page, encoding="utf-8")


def write_csv(runs, destination):
    with Path(destination).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("case", "t", "x", "u", "reference", "absolute_error"))
        for run in runs:
            for i, time in enumerate(run.times):
                for j, x in enumerate(run.x):
                    value = run.u[i, j]
                    comparison = ("", "")
                    if run.reference is not None:
                        exact = run.reference[i, j]
                        comparison = (exact, abs(value - exact))
                    writer.writerow((run.case, time, x, value, *comparison))


def parser():
    options = argparse.ArgumentParser(
        description="Simulate periodic KdV waves. Without output flags a local viewer opens.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    options.add_argument("--case", choices=("all", *CASES), default="all", help="experiment")
    descriptions = {
        "length": "periodic domain length",
        "points": "even number of grid points",
        "duration": "final simulation time",
        "dt": "maximum integration step",
        "frames": "saved frames including both endpoints",
        "speed": "single soliton speed",
        "fast": "faster collision speed",
        "slow": "slower collision speed",
        "amplitude": "initial Gaussian peak",
        "width": "initial Gaussian standard deviation",
    }
    for name, default in asdict(Config()).items():
        options.add_argument("--" + name, type=type(default), default=default, help=descriptions[name])
    options.add_argument("--html", type=Path, help="save a self-contained interactive HTML file")
    options.add_argument("--csv", type=Path, help="save all grid values in long-form CSV")
    options.add_argument("--open", action="store_true", help="open the viewer after export")
    return options


def main(argv=None):
    options = parser()
    args = options.parse_args(argv)
    config = Config(**{key: getattr(args, key) for key in asdict(Config())})
    cases = CASES if args.case == "all" else (args.case,)
    if args.html and args.csv and args.html.resolve() == args.csv.resolve():
        options.error("Choose different HTML and CSV paths.")
    launch = args.open or (args.html is None and args.csv is None)
    if (args.html or launch) and config.frames * config.points * len(cases) > 4_000_000:
        options.error("Viewer too large. Reduce frames, grid points or number of experiments.")
    try:
        for case in cases:
            config.validate(case)
        runs = [simulate(case, config) for case in cases]
        for run in runs:
            error = run.error
            drift = max(abs(run.squared_norm / run.squared_norm[0] - 1))
            result = f"{run.case}: max relative squared norm drift {drift:.3e}"
            if error is not None:
                result += f", max absolute error {error.max():.3e}"
            print(result)
        if args.csv:
            write_csv(runs, args.csv)
            print(f"CSV: {args.csv.resolve()}")
        if launch and not args.html:
            with tempfile.NamedTemporaryFile(suffix=".html", prefix="kdv-", delete=False) as tmp:
                args.html = Path(tmp.name)
        if args.html:
            write_html(runs, args.html)
            print(f"Viewer: {args.html.resolve()}")
            if launch and not webbrowser.open(args.html.resolve().as_uri()):
                print("Open the viewer path above in a browser.")
    except (ValueError, OSError) as exc:
        options.error(str(exc))


if __name__ == "__main__":
    main()
