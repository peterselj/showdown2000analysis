"""Rebuild the showdown2000.fun results from the data in data/raw/, and optionally publish.

One command for everything that happens after a fresh pull of the Leaders tables:
  1. keeps a dated copy of the pull in data/raw/snapshots/<date>/ (git-ignored), so later pulls
     can be compared with it (what changed, results over the last N days)
  2. runs the tests
  3. rebuilds the results and the explorer page (build_sd2000.py)
  4. with --publish, pushes the page to GitHub Pages (publish_site.py)

Usage:  python scripts/refresh.py              # snapshot, test, build
        python scripts/refresh.py --publish    # ... and update the live page

This does not fetch new game results: those are only visible inside the showdown2000.fun app
after signing in (see README: "How the showdown2000.fun data was collected"). Pull them first,
set "collected" in data/raw/sd2000_meta.json to the day of the pull, then run this.
"""
import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
FILES = ["sd2000_hitters.psv", "sd2000_pitchers.psv", "sd2000_meta.json"]


def snapshot() -> str:
    """Copy the current pull to data/raw/snapshots/<collected date>/. Returns the date."""
    missing = [f for f in FILES if not (RAW / f).exists()]
    if missing:
        sys.exit(f"Missing in {RAW}: {', '.join(missing)} (see README: how the data was collected)")
    day = json.loads((RAW / "sd2000_meta.json").read_text(encoding="utf-8")).get("collected")
    if not day:
        sys.exit('sd2000_meta.json has no "collected" date; set it to the day of the pull (YYYY-MM-DD)')
    dest = RAW / "snapshots" / day
    if dest.exists():
        changed = [f for f in FILES if (dest / f).read_bytes() != (RAW / f).read_bytes()]
        if changed:
            sys.exit(f"{dest} already holds a different pull ({', '.join(changed)} differ). If this is a new "
                     f'pull, update "collected" in sd2000_meta.json; an old snapshot is never overwritten.')
        print(f"Snapshot {day} already saved.")
    else:
        dest.mkdir(parents=True)
        for f in FILES:
            shutil.copyfile(RAW / f, dest / f)
        print(f"Saved snapshot {day} to {dest}")
    days = sorted(p.name for p in (RAW / "snapshots").iterdir() if p.is_dir())
    print("Snapshots on file: " + ", ".join(days))
    return day


def run(*args: str) -> None:
    print("$", " ".join(args))
    subprocess.run(args, cwd=ROOT, check=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--publish", action="store_true", help="also push the page to GitHub Pages")
    ap.add_argument("--skip-tests", action="store_true", help="don't run the tests first")
    args = ap.parse_args()

    day = snapshot()
    if not args.skip_tests:
        run(sys.executable, "-m", "pytest", "-q")
    run(sys.executable, "scripts/build_sd2000.py")
    if args.publish:
        run(sys.executable, "scripts/publish_site.py")
    else:
        print(f"Built from the {day} pull. Preview results/site/index.html, then run with --publish.")


if __name__ == "__main__":
    main()
