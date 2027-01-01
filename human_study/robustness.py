"""The three tests of the plan with any one or any two of the six annotators left out.

    robustness.py RATINGS

The tests come from analyze.py, unchanged, whose report has the plan's other checks."""

import itertools
import sys

import numpy as np

import analyze as A

items, grades, rating, _ = A.load(sys.argv[1])
found = []
for n in (1, 2):
    for left_out in itertools.combinations("ABCDEF", n):
        scores = A.question_scores(items, grades, rating, dict(drop=set(left_out), binary=False, exp=False, models=None))
        rng = np.random.default_rng(20261207)
        tests = A.primary(scores, 0.05, rng)
        gaps = A.gap_correlation(scores, rng, n=200, splits=2)  # only its estimate is used here
        low, high = tests["h2_diff"]["lo90"], tests["h2_diff"]["hi90"]
        found.append((tests["h1"]["est"], low, high, gaps["est"]))
        print(f"without {' and '.join(left_out):8s} sides with the arena {found[-1][0]:.1f}%, synthetic minus original "
              f"90% CI [{low:+.1f}, {high:+.1f}], correlation of the gaps {gaps['est']:.2f}", flush=True)
side, low, high, gap = zip(*found)
print(f"all: sides with the arena {min(side):.0f} to {max(side):.0f}%, difference within 10 points in "
      f"{sum(a > -10 and b < 10 for a, b in zip(low, high))} of {len(found)}, correlation {min(gap):.2f} to {max(gap):.2f}")
