"""Publish the showdown2000.fun explorer to GitHub Pages.

This folder lives inside the site's own repo, github.com/peterselj/showdown2000analysis, which
GitHub Pages serves from the repo root at https://peterselj.github.io/showdown2000analysis/.
This copies results/site/index.html (written by build_sd2000.py: the same page, without other
players' team names) to the repo root, commits only that file, and pushes.

Usage:  python scripts/build_sd2000.py && python scripts/publish_site.py
Needs git and a GitHub login with push access (gh auth login).

Only index.html is ever staged, by name. data/raw/ and results/ hold other players' team
names; they are git-ignored, and this script never runs `git add -A`, so they cannot ride along.
"""
import shutil
import subprocess
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent          # analysis/
SITE = ROOT.parent                                      # repo root, served by GitHub Pages
PAGE = ROOT / "results" / "site" / "index.html"


def run(*args):
    print("$", " ".join(args))
    subprocess.run(args, cwd=SITE, check=True)


def main() -> None:
    if not PAGE.exists():
        sys.exit(f"{PAGE} missing: run python scripts/build_sd2000.py first")
    staged = subprocess.run(["git", "diff", "--cached", "--name-only"], cwd=SITE,
                            capture_output=True, text=True, check=True).stdout.split()
    if staged:
        sys.exit("Other changes are already staged; commit or unstage them first:\n  " + "\n  ".join(staged))
    branch = subprocess.run(["git", "branch", "--show-current"], cwd=SITE,
                            capture_output=True, text=True, check=True).stdout.strip()
    shutil.copyfile(PAGE, SITE / "index.html")
    (SITE / ".nojekyll").touch()                        # serve the files as they are
    run("git", "add", "index.html", ".nojekyll")
    if subprocess.run(["git", "diff", "--cached", "--quiet"], cwd=SITE).returncode == 0:
        print("Nothing changed; the site is already up to date.")
        return
    run("git", "commit", "-m", f"Update card results ({date.today().isoformat()})")
    run("git", "push", "origin", "HEAD")
    if branch == "main":
        print("Pushed. GitHub Pages updates https://peterselj.github.io/showdown2000analysis/ in a minute or two.")
    else:
        print(f"Pushed branch {branch}. The live page changes only once this reaches main.")


if __name__ == "__main__":
    main()
