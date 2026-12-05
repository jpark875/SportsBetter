"""Dec 5 2026 props.
Edey rebounds: MEM @ POR (POR -4, total 224 -> MEM ~110). Edey 6.9 reb / 19.9 min (17 g); rookie yr ~0.39 reb/min.
  Left-ankle management all season (sat Dec 1, left Nov 25 after 9 min). Facing Clingan (elite rebounder).
Robinson 3PM: DET vs BOS (BOS -5, total 207.5 -> DET ~101). Back from quad strain: 2-7 (21 min) and 1-7 (27 min).
  Pre-injury ~9 3PA in ~30 min at 41-45%; career 40.3%. Cade out -> more shooting volume.
"""
import math, random

def pois(rng, lam):
    L, k, p = math.exp(-lam), 0, 1.0
    while True:
        p *= rng.random()
        if p <= L: return k
        k += 1

def score(rng, spread, total):
    z1, z2 = rng.gauss(0, 1), rng.gauss(0, 1)
    f = (total + spread) / 2 + 11 * z1
    d = (total - spread) / 2 + 11 * (0.35 * z1 + math.sqrt(1 - 0.35**2) * z2)
    return f, d

def edey(rng):
    por, mem = score(rng, 4, 224)
    m = rng.gauss(21.0, 3.5)
    if rng.random() < 0.12: m -= rng.uniform(3, 8)          # foul trouble (high-foul big)
    m -= min(10, max(0, abs(por - mem) - 14) * 0.45)        # blowout
    if rng.random() < 0.05: m *= rng.uniform(0.3, 0.7)      # ankle flare / early exit
    m = max(m, 0)
    rate = 0.36 * 0.94 * ((por + mem) / 224)                 # blended rate x Clingan x game misses
    return pois(rng, rate * m * rng.gammavariate(6, 1 / 6)), m

def robinson(rng):
    bos, det = score(rng, 5, 207.5)
    m = rng.gauss(27.5, 3.5)
    m -= min(10, max(0, abs(bos - det) - 14) * 0.45)
    if rng.random() < 0.03: m *= rng.uniform(0.3, 0.7)      # quad re-aggravation
    m = max(m, 0)
    att_rate = 0.30 * 1.05 * 0.97 * math.exp(rng.gauss(0, 0.20))  # Cade out, BOS D
    att = pois(rng, att_rate * m)
    pct = min(max(rng.gauss(0.38, 0.045), 0.2), 0.6)          # talent ~39-40%, small rust haircut
    return sum(rng.random() < pct for _ in range(att)), att, m

def report(name, vals, lines):
    n = len(vals); s = sorted(vals)
    print(f"{name}: mean {sum(s)/n:.2f}  median {s[n//2]}  10/25/75/90 pct {[s[int(n*q)] for q in (.1,.25,.75,.9)]}")
    for l in lines: print(f"   Over {l}: {sum(v > l for v in s)/n:.1%}")
    dist = {k: sum(v == k for v in s)/n for k in range(0, 8)}
    print("   dist:", {k: f"{v:.0%}" for k, v in dist.items()})

rng = random.Random(1205); N = 60000
E = [edey(rng) for _ in range(N)]
print(f"Edey minutes {sum(m for _, m in E)/N:.1f}")
report("Edey REB", [r for r, _ in E], [4.5, 5.5, 6.5, 7.5, 8.5, 9.5])
R = [robinson(rng) for _ in range(N)]
print(f"\nRobinson minutes {sum(r[2] for r in R)/N:.1f}  3PA {sum(r[1] for r in R)/N:.1f}")
report("Robinson 3PM", [r[0] for r in R], [1.5, 2.5, 3.5, 4.5])
