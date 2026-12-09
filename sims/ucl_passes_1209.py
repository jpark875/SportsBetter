"""Minute-by-minute UCL sim (Dec 9 2026): pass attempts for Oblak, Diogo Costa, Bellingham, Berke Ozer.

Each match is played minute by minute (90 + 4-9 stoppage) with:
  - goals for both sides from market-implied xG (per-game strength draws), trailing side pushes harder late;
  - possession share drawn per game around the expected split, shifting with game state after 55'
    (leader cedes the ball, trailer pushes);
  - the focus team's passing tempo per possession-minute, reduced a bit by the opponent's press;
  - for a goalkeeper, pass attempts come from
      * build-up / back-passes: team passes x keeper share, raised when the opponent presses
        (much more for keepers who build short - Costa, Ozer - than for a direct keeper - Oblak),
      * restarts: goal kicks (opponent shots off target + other balls out), held saves, claimed crosses,
        own-half free kicks;
  - for Bellingham: team passes x his share while on the pitch, with a substitution model.
The keeper / player share is CALIBRATED so that a 'typical game' scenario reproduces the player's real average
(Oblak ~27.5, Costa ~31 domestic, Ozer ~41 UCL, Bellingham ~36), then the same model is run on tonight's matchup.
"""
import math
import random
import sys

N = int(sys.argv[1]) if len(sys.argv) > 1 else 10000


def poisson(rng, lam):
    if lam <= 0:
        return 0
    if lam > 30:
        return max(0, round(rng.gauss(lam, math.sqrt(lam))))
    L, k, p = math.exp(-lam), 0, 1.0
    while True:
        p *= rng.random()
        if p <= L:
            return k
        k += 1


def play(rng, S, share, kind):
    """One match from the focus player's team's view. Returns (passes, team_goals, opp_goals, minutes_played)."""
    poss0 = min(max(S["poss"] + rng.gauss(0, 0.04), 0.2), 0.8)
    tempo = S["rate"] * rng.gauss(1, 0.07) * (1 - 0.12 * (S["opp_press"] - 0.5))
    txg = S["txg"] * math.exp(rng.gauss(0, 0.15))
    oxg = S["oxg"] * math.exp(rng.gauss(0, 0.15))
    style = math.exp(rng.gauss(0, 0.12))            # how much the keeper / player is used tonight
    total = 90 + rng.randint(4, 9)
    tg = og = 0
    lam_poss = 0.0       # expected focus-team passes in possession (weighted by on-pitch for a midfielder)
    lam_opp_min = 0.0    # opponent possession minutes
    opp_shots = 0.0
    sub_at = 999
    if kind == "mid" and rng.random() < S["sub_p"]:
        sub_at = rng.uniform(60, 84)
    for m in range(total):
        diff = tg - og
        adj = 0.0
        if m > 55 and diff != 0:
            adj = (-0.05 - (0.03 if m > 75 else 0)) if diff > 0 else (0.06 + (0.03 if m > 75 else 0))
        p = min(max(poss0 + adj, 0.2), 0.8)
        push_t = 1.15 if (diff < 0 and m > 60) else (0.9 if (diff > 0 and m > 60) else 1.0)
        push_o = 1.15 if (diff > 0 and m > 60) else (0.9 if (diff < 0 and m > 60) else 1.0)
        if rng.random() < txg / 90 * push_t:
            tg += 1
        if rng.random() < oxg / 90 * push_o:
            og += 1
        if kind == "mid" and m == int(sub_at) and abs(tg - og) >= 2:
            pass
        if kind == "mid" and m >= sub_at:
            continue
        lam_poss += tempo * p
        lam_opp_min += 1 - p
        opp_shots += oxg / 0.115 / 90 * push_o
    if kind == "gk":
        press_mult = 1 + S["kp"] * (S["opp_press"] - 0.5) * 2
        build = poisson(rng, lam_poss * share * press_mult * style)
        goal_kicks = poisson(rng, opp_shots * 0.36 + lam_opp_min * 0.05)
        held = sum(rng.random() < 0.5 for _ in range(poisson(rng, opp_shots * 0.22)))
        claims = poisson(rng, lam_opp_min * 0.035)
        fks = poisson(rng, 0.025 * total)
        return build + goal_kicks + held + claims + fks, tg, og, total
    passes = poisson(rng, lam_poss * share * style)
    return passes, tg, og, min(total, sub_at)


def calibrate(rng, S, target, kind, n=6000):
    """Find the share so that the typical-game mean equals target (passes are linear in share for the build part)."""
    lo = [play(rng, S, 0.0, kind)[0] for _ in range(n)]
    hi = [play(rng, S, 0.05, kind)[0] for _ in range(n)]
    base, slope = sum(lo) / n, (sum(hi) - sum(lo)) / n / 0.05
    return (target - base) / slope


PLAYERS = {
    # typical = scenario behind his season average; tonight = this matchup (team view of the focus player)
    "Oblak (Less 35.5)": dict(kind="gk", target=27.5, line=35.5, side="less",
        typical=dict(txg=1.55, oxg=1.0, poss=0.50, opp_press=0.5, rate=8.75, kp=0.3),
        # @ PSV: ATM ~51% win, PSV press hard (fades late), ATM cede ball (~46%), PSV ~1.2 xG
        tonight=dict(txg=1.55, oxg=1.20, poss=0.46, opp_press=0.80, rate=8.75, kp=0.3)),
    "Diogo Costa (More 39.5)": dict(kind="gk", target=31.0, line=39.5, side="more",
        typical=dict(txg=2.0, oxg=0.7, poss=0.60, opp_press=0.4, rate=9.0, kp=0.9),
        # @ Anfield: LIV 1/2 fav (~2.1 xG), Porto ~38-40% ball, Farioli builds short vs Liverpool press
        tonight=dict(txg=0.95, oxg=2.10, poss=0.39, opp_press=0.70, rate=9.0, kp=0.9)),
    "Bellingham (More 38.5)": dict(kind="mid", target=36.0, line=38.5, side="more",
        typical=dict(txg=2.0, oxg=1.0, poss=0.58, opp_press=0.5, rate=10.2, sub_p=0.30),
        # @ Emirates: ARS slight fav, Mourinho cedes ball (~45%), Arsenal press, free role behind Mbappe
        tonight=dict(txg=1.35, oxg=1.55, poss=0.45, opp_press=0.75, rate=10.2, sub_p=0.30)),
    "Berke Ozer (Less 37.5)": dict(kind="gk", target=41.0, line=37.5, side="less",
        typical=dict(txg=1.3, oxg=1.4, poss=0.48, opp_press=0.6, rate=9.1, kp=0.9),
        # @ Stuttgart: STU ~52% win (1.75 xG), Lille ~45% ball, Stuttgart press, Genesio builds through keeper
        tonight=dict(txg=1.20, oxg=1.75, poss=0.45, opp_press=0.70, rate=9.1, kp=0.9)),
}


def main():
    rng = random.Random(1209)
    print(f"{N:,} simulations per match\n")
    for name, P in PLAYERS.items():
        share = calibrate(rng, P["typical"], P["target"], P["kind"])
        chk = [play(rng, P["typical"], share, P["kind"])[0] for _ in range(4000)]
        res = [play(rng, P["tonight"], share, P["kind"]) for _ in range(N)]
        v = sorted(r[0] for r in res)
        n = len(v)
        over = sum(x > P["line"] for x in v) / n
        win = over if P["side"] == "more" else 1 - over
        tg = sum(r[1] for r in res) / n
        og = sum(r[2] for r in res) / n
        print(f"{name}")
        print(f"   calibration: typical-game mean {sum(chk) / len(chk):.1f} (target {P['target']})")
        print(f"   tonight: mean {sum(v) / n:.1f}, median {v[n // 2]}, 10-90% range {v[n // 10]}-{v[9 * n // 10]}"
              f"   | sim score (his team) {tg:.2f}-{og:.2f}")
        print(f"   P(More {P['line']}) = {over:.1%}  ->  your pick ({P['side'].upper()}) hits {win:.1%}")
        # game-state split
        lead = [r[0] for r in res if r[1] > r[2]]
        trail = [r[0] for r in res if r[1] < r[2]]
        if lead and trail:
            print(f"   his team wins: avg {sum(lead) / len(lead):.1f} passes | his team loses: avg {sum(trail) / len(trail):.1f}")
        print()


if __name__ == "__main__":
    main()
