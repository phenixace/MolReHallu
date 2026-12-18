"""Validate the revision with archived data, without network access or model calls."""
import argparse
import csv
import hashlib
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from itertools import zip_longest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
ANALYSIS = HERE / "Analysis"
DATA = HERE / "Source_Data"


def hashes():
    entries = (HERE / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines()
    for entry in entries:
        digest, name = entry.split("  ", 1)
        if hashlib.sha256((HERE / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Checksum mismatch for {name}")
    print(f"Verified {len(entries)} SHA-256 digests.", flush=True)


def equal(x, y):
    if x == y:
        return True
    try:
        return math.isclose(float(x), float(y), rel_tol=1e-10, abs_tol=1e-13)
    except ValueError:
        return False


def compare_csv(path, reference):
    with path.open(newline="", encoding="utf-8") as f, reference.open(newline="", encoding="utf-8") as g:
        for i, (a, b) in enumerate(zip_longest(csv.reader(f), csv.reader(g)), 1):
            if a is None or b is None or len(a) != len(b) or not all(map(equal, a, b)):
                raise ValueError(f"Different values in {reference.name}, row {i}")


def verify(tmp, full):
    analysis = tmp / "Analysis"
    shutil.copytree(ANALYSIS, analysis)
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", MPLCONFIGDIR=str(tmp / "mpl"),
               PYTHONPATH=os.pathsep.join((str(analysis), str(ROOT))))

    def run(script, *args):
        print("\nChecking", script, flush=True)
        subprocess.run([sys.executable, "-B", analysis / script, *args], cwd=ROOT, env=env, check=True)

    run(HERE / "reactions.py")
    run(HERE / "validation.py")
    run("scoring/verify_scoring.py", "--book", DATA / "Supplementary_Table_2.xlsx")
    run("verify_comparisons.py", DATA)
    run("protocol/verify_tables.py")
    run("protocol/validate_entropy.py")
    run("blind/reproduce.py")
    run("fig4a/summarize.py")
    run("fig6/check_fig6.py", "--book", DATA / "Source_Data_Figure_6.xlsx")
    if full:
        run(HERE / "overlap.py")
        run(HERE / "structures.py")
        run("fig123/rebuild.py")
        run("fig6/bounds4c.py", ROOT, analysis)
        run("check_figure_tables.py", "--books", DATA)
        run("protocol/filter_entropy.py")
        run("scoring/context_check.py", "--out", analysis / "scoring")
        run("scoring/verify_elements.py")
        run("scoring/score_checks.py")
        run("MolEdit_check/check.py")
        run("fig5e/rebuild.py")
        run("fig5e/early_5d.py", ROOT)
        run("spans/extract_spans.py", "--root", ROOT, "--paired", analysis / "fig5e/paired.csv")
        run("fig6/summarize_replay.py", "--out", tmp / "revised")
        run("fig6/check_fig6.py", "--revised", tmp / "revised", "--book", DATA / "Source_Data_Figure_6.xlsx")
        for ref in (ANALYSIS / "fig6/revised").glob("*.csv"):
            compare_csv(tmp / "revised" / ref.name, ref)
    run("fig5e/paired_coverage_check.py")
    for ref in ANALYSIS.rglob("*.csv"):
        path = analysis / ref.relative_to(ANALYSIS)
        if path.read_bytes() != ref.read_bytes():
            compare_csv(path, ref)
    print("\nAll requested checks passed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="Also reconstruct from the repository's response and training data")
    opts = parser.parse_args()
    if not __debug__:
        parser.error("Run without -O.")
    hashes()
    with tempfile.TemporaryDirectory(prefix="molrehallu_") as temp:
        verify(Path(temp), opts.full)
