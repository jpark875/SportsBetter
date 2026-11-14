"""Score the sim's track record from tracker/picks.csv.

Usage: python tracker/report.py [path/to/picks.csv]

- "Favored side right": the sim's favored side won (sim_prob >= 0.5 and the pick hit, or
  sim_prob < 0.5 and it missed). Parlays (notes start with "parlay") are reported separately.
- Calibration: picks grouped by the probability of the sim's favored side, compared with how often
  that side actually won.
- Brier score: mean (sim_prob - result)^2. 0.25 = coin-flip guessing; lower is better.
"""
import csv
import sys
from pathlib import Path

path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).with_name("picks.csv")
rows = list(csv.DictReader(path.open()))

settled = [r for r in rows if r["outcome"] in ("hit", "miss")]
legs = [r for r in settled if not r["notes"].lower().startswith("parlay")]
parlays = [r for r in settled if r["notes"].lower().startswith("parlay")]
counts = {}
for r in rows:
    counts[r["outcome"]] = counts.get(r["outcome"], 0) + 1

print(f"{len(rows)} picks logged: " + ", ".join(f"{v} {k}" for k, v in sorted(counts.items())))


def summary(sub, label):
    if not sub:
        return
    p = [float(r["sim_prob"]) for r in sub]
    y = [1 if r["outcome"] == "hit" else 0 for r in sub]
    fav = [(pi if pi >= 0.5 else 1 - pi, yi if pi >= 0.5 else 1 - yi) for pi, yi in zip(p, y)]
    right = sum(f[1] for f in fav)
    brier = sum((pi - yi) ** 2 for pi, yi in zip(p, y)) / len(p)
    exp = sum(f[0] for f in fav)
    print(f"\n{label}: {len(sub)} settled")
    print(f"  favored side right {right}/{len(sub)} ({right / len(sub):.0%}); sim expected {exp:.1f} ({exp / len(sub):.0%})")
    print(f"  Brier {brier:.3f} (coin flip 0.250)")
    for lo, hi in ((0.5, 0.6), (0.6, 0.7), (0.7, 0.8), (0.8, 1.01)):
        b = [f for f in fav if lo <= f[0] < hi]
        if b:
            avg = sum(f[0] for f in b) / len(b)
            print(f"  {lo:.0%}-{min(hi, 1):.0%}: {sum(f[1] for f in b)}/{len(b)} won ({sum(f[1] for f in b) / len(b):.0%}) vs sim avg {avg:.0%}")


summary(legs, "All single picks")
for sport in sorted({r["sport"] for r in legs}):
    summary([r for r in legs if r["sport"] == sport], f"  {sport}")
if parlays:
    print("\nParlays: " + "; ".join(f"{r['event']} (sim {float(r['sim_prob']):.0%}) {r['outcome']}" for r in parlays))
pend = [r for r in rows if r["outcome"] == "pending"]
if pend:
    print("\nPending: " + "; ".join(f"{r['pick']} {r['side']} {r['line']} ({float(r['sim_prob']):.0%})".replace("  ", " ") for r in pend))
