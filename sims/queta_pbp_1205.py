"""Harsh possession-by-possession sim: Neemias Queta points, BOS @ DET, Dec 5 2026 (NBA Cup QF).

Market: BOS -5, total 207.5  ->  BOS ~106.3, DET ~101.3 on ~98 possessions each.
DET OUT: Cunningham, Duren, Onyenso, Prince  -> thin DET frontcourt (helps Queta on the glass / at the rim).

Each game:
  - Pace and team efficiency are drawn per game; every BOS and DET possession is played in order with a clock.
  - Queta plays a starter rotation (Q1 open ~7.5 min, Q2 return ~4.5, Q3 open ~7, Q4 return ~5), with a per-game
    coach draw (small-ball / matchup nights cut his stints).
  - Fouls: per-minute foul rate while on the floor. Sits with 2 in Q1, 3 in the 1st half, 4 in Q3, 5 until the last
    4 min, out at 6.
  - Blowout: margin >= 18 with <= 6 min left (or >= 25 with <= 9 min) -> starters done.
  - Early injury exit chance.
  - On each BOS possession with Queta on the floor: his own shot (lob / short roll / hook), a foul-drawing trip,
    or a putback after a teammate miss and Queta offensive rebound. Rates carry a game usage draw and a
    shooting-night draw; FT% 0.64.
"""
import math
import random
import sys

HARSH = "--neutral" not in sys.argv
N = 40000


def sim_game(rng, k):
    pace = rng.gauss(98, 3.5)
    bos_ppp = 106.3 / 98 * math.exp(rng.gauss(0, 0.06))
    det_ppp = 101.3 / 98 * math.exp(rng.gauss(0, 0.06))
    usage = math.exp(rng.gauss(0, 0.30 if HARSH else 0.20))  # touches night
    shoot = min(rng.gauss(1.0, 0.08 if HARSH else 0.06), 1.25)  # finishing night
    # coach / matchup draw: how long his stints run tonight (small-ball nights cut him)
    if HARSH and rng.random() < 0.15:
        stint = rng.uniform(0.60, 0.85)
    else:
        stint = rng.gauss(1.0, 0.08)
    # stint plan per quarter: (start, end) minutes into the quarter on the floor
    plan = {
        1: [(0, 8.0 * stint)],
        2: [(12 - 5.0 * stint, 12)],
        3: [(0, 7.5 * stint)],
        4: [(12 - 5.0 * stint, 12)],
    }
    foul_rate = (4.4 if HARSH else 3.8) / 36  # fouls per minute on the floor (rim-protecting big)
    inj = rng.random() < (0.015 if HARSH else 0.01)
    inj_t = rng.uniform(0, 48)

    bos = det = 0
    pts = fouls = 0
    mins = 0.0
    out = False
    poss_q = max(int(round(pace / 4)), 18)
    for q in (1, 2, 3, 4):
        dt = 12 / (2 * poss_q)
        t = 0.0
        sat_for_fouls = False
        for _ in range(poss_q):
            for side in ("BOS", "DET"):
                gt = (q - 1) * 12 + t
                left = 48 - gt
                on = (not out) and any(a <= t < b for a, b in plan[q])
                # foul-trouble rules
                if fouls >= 6:
                    on = False
                elif q == 1 and fouls >= 2:
                    on = False
                elif q == 2 and fouls >= 3:
                    on = False
                elif q == 3 and fouls >= 4:
                    on = False
                elif q == 4 and fouls == 5 and left > 4:
                    on = False
                # foul trouble in Q4 with time left pulls him in earlier if it's close
                if q == 4 and not out and fouls < 5 and abs(bos - det) <= 6 and left <= 7:
                    on = True
                margin = abs(bos - det)
                if (margin >= 18 and left <= 6) or (margin >= 25 and left <= 9):
                    on = False
                if inj and gt >= inj_t:
                    out = True
                    on = False
                if on:
                    mins += dt
                    if rng.random() < foul_rate * dt:
                        fouls += 1
                if side == "BOS":
                    p = 0.0
                    if on:
                        r = rng.random()
                        a = k * usage
                        if r < 0.135 * a:  # own FGA (lob / short roll / hook)
                            kind = rng.random()
                            fg = (0.80 if kind < 0.40 else 0.55 if kind < 0.75 else 0.48) * shoot
                            if rng.random() < fg:
                                p += 2
                                if rng.random() < 0.06:  # and-one
                                    p += rng.random() < 0.64
                            elif rng.random() < 0.10:  # missed but fouled
                                p += sum(rng.random() < 0.64 for _ in range(2))
                        elif r < (0.135 + 0.028) * a:  # shooting-foul trip
                            p += sum(rng.random() < 0.64 for _ in range(2))
                        else:
                            # teammate shot; miss -> Queta OREB -> putback
                            if rng.random() < 0.50 and rng.random() < (0.125 if HARSH else 0.135) * usage ** 0.5:
                                if rng.random() < 0.62:
                                    if rng.random() < 0.66 * shoot:
                                        p += 2
                                    elif rng.random() < 0.12:
                                        p += sum(rng.random() < 0.64 for _ in range(2))
                    pts += p
                    # team score (Queta's points are part of the possession)
                    bos += p if p else _poss_pts(rng, bos_ppp * 0.96)
                else:
                    det += _poss_pts(rng, det_ppp)
                t += dt
    # OT if tied (5 min, he plays it if available)
    ot = 0
    while bos == det:
        ot += 1
        bos += round(rng.gauss(11, 3.5))
        det += round(rng.gauss(11, 3.5))
        if not out and fouls < 6:
            mins += 4
            pts += sum(2 for _ in range(4) if rng.random() < 0.5 * k * usage * 0.6)
    return pts, mins, fouls, bos, det, out


def _poss_pts(rng, ppp):
    # 0/1/2/3 mix with mean ~ppp
    r = rng.random()
    sc = ppp / 1.12
    p3, p2, p1 = 0.12 * sc, 0.36 * sc, 0.04 * sc
    if r < p3:
        return 3
    if r < p3 + p2:
        return 2
    if r < p3 + p2 + p1:
        return 1
    return 0


def run(k, seed=1205, n=N):
    rng = random.Random(seed)
    return [sim_game(rng, k) for _ in range(n)]


def summarize(rows):
    pts = sorted(r[0] for r in rows)
    n = len(pts)
    mean = sum(pts) / n
    mins = sum(r[1] for r in rows) / n
    fouled_out = sum(r[2] >= 6 for r in rows) / n
    ft4 = sum(r[2] >= 4 for r in rows) / n
    bos = sum(r[3] for r in rows) / n
    det = sum(r[4] for r in rows) / n
    print(f"mode={'HARSH' if HARSH else 'neutral'}  mean pts {mean:.2f}  median {pts[n // 2]}  "
          f"min {mins:.1f}  BOS {bos:.1f} DET {det:.1f}")
    print(f"4+ fouls {ft4:.1%}  fouled out {fouled_out:.1%}  injured {sum(r[5] for r in rows) / n:.1%}")
    print("pct 10/25/50/75/90:", [pts[int(n * q)] for q in (0.10, 0.25, 0.50, 0.75, 0.90)])
    for line in (5.5, 7.5, 8.5, 9.5, 10.5, 11.5, 12.5, 13.5, 14.5, 16.5):
        print(f"  Over {line:>4}: {sum(p > line for p in pts) / n:.1%}")
    # minutes buckets
    for lo, hi in ((0, 18), (18, 22), (22, 26), (26, 60)):
        sub = [r[0] for r in rows if lo <= r[1] < hi]
        if sub:
            print(f"  {lo}-{hi} min: {len(sub) / n:.0%} of games, avg {sum(sub) / len(sub):.1f} pts")


if __name__ == "__main__":
    k = float(next((a.split("=")[1] for a in sys.argv if a.startswith("k=")), 1.0))
    summarize(run(k))
