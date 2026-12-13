"""
NYC congestion pricing and Manhattan sale prices - pipeline runner.

Runs the project end to end in a fixed order, one stage after another:

    bronze    pull the public data sets into data/bronze/ (needs internet)
    silver    clean the sales and attach study groups (data/silver/)
    analysis  price models, policy comparison, checks and figures (reports/)
    gold      aggregate tables for the dashboard (data/gold/)
    report    the final report as Markdown, Word and PDF (reports/drafts/)

Each step is the same `python -m src.<module>` command that can be run by
hand; the runner stops at the first step that fails.

Functions:
    steps_between - the steps from one stage to another, in order
    run_steps     - run the steps and report each one's time

Run:
    python -m src.pipeline                      every stage
    python -m src.pipeline --from silver        skip the data pull
    python -m src.pipeline --from gold --to gold
    python -m src.pipeline --dry-run            list the commands only
"""

# Standard library imports
import argparse
import subprocess
import sys
import time

# Local imports
from src import layers


STAGES = {
    "bronze": [["ingest"], ["ingest", "--311"]],
    "silver": [["clean"], ["zone"]],
    "analysis": [["model"], ["event_study"], ["leakage"], ["model_diagnostics"],
                 ["cleaning_effects"], ["deep_validation"], ["edge_pluto_audit"],
                 ["text311"], ["validate_report"]],
    "gold": [["gold"]],
    "report": [["build_report"], ["build_pdf"]],
}
STAGE_NAMES = list(STAGES)


def steps_between(first="bronze", last="report"):
    """[(stage, [module, args...]), ...] from stage `first` to stage `last`, inclusive."""
    start, stop = STAGE_NAMES.index(first), STAGE_NAMES.index(last)
    if start > stop:
        raise ValueError(f"stage {first!r} comes after {last!r}")
    return [(stage, step) for stage in STAGE_NAMES[start:stop + 1] for step in STAGES[stage]]


def _command(step):
    module, *args = step
    return [sys.executable, "-m", f"src.{module}", *args]


def run_steps(steps, dry_run=False):
    """Run each step from the project folder; return 0, or the first failing exit code."""
    for stage, step in steps:
        command = _command(step)
        label = f"[{stage}] python -m src.{' '.join(step)}"
        if dry_run:
            print(label)
            continue
        print(f"{label} ...", flush=True)
        started = time.time()
        result = subprocess.run(command, cwd=layers.PROJECT_DIR, stdout=subprocess.DEVNULL)
        if result.returncode != 0:
            print(f"{label} failed (exit {result.returncode})", file=sys.stderr)
            return result.returncode
        print(f"{label} done in {time.time() - started:.0f}s", flush=True)
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run the project pipeline stage by stage.")
    parser.add_argument("--from", dest="first", choices=STAGE_NAMES, default="bronze",
                        help="first stage to run (default: bronze)")
    parser.add_argument("--to", dest="last", choices=STAGE_NAMES, default="report",
                        help="last stage to run (default: report)")
    parser.add_argument("--dry-run", action="store_true", help="list the commands without running them")
    args = parser.parse_args(argv)
    return run_steps(steps_between(args.first, args.last), dry_run=args.dry_run)


if __name__ == "__main__":
    sys.exit(main())
