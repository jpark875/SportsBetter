"""Possession-by-possession sim, Sun Dec 6 2026 PrizePicks 6-pick flex.

Each game: pace + team efficiency drawn per game; every possession is played on a clock with the running score.
Each player follows a quarter-by-quarter rotation plan (fraction of each quarter on the floor), with
 - foul trouble (early 2nd foul in Q1 / 3rd in 1st half / 5th in Q4 benching),
 - blowout benching (margin >= 20 with <= 8 min left, or >= 15 with <= 4 min left),
 - a small early-exit chance (higher for players with a current knock),
 - game-level usage / shooting / form draws.
On each team possession with the player on the floor he may: take a 2PA, a 3PA, an FT trip, turn it over, or
record an assist; on each possession (either end) he may grab a rebound / steal / block. Per-possession rates come
from per-game averages divided by expected on-floor possessions.
"""
import math
import random

N = 30000

# game: (fav, dog, spread for fav, total, pace)
GAMES = {
    "HOU-PHX": ("HOU", "PHX", 9.5, 221.0, 99),
    "NYK-WAS": ("NYK", "WAS", 11.0, 218.0, 100),
    "CLE-ORL": ("CLE", "ORL", 1.5, 223.0, 99),
    "LAL-OKC": ("LAL", "OKC", 1.5, 224.0, 100),
}

# per-game rates at normal minutes.  keys: 2pa 3pa fta ftp 2p 3p reb ast stl blk tov
PLAYERS = {
    "Amen": dict(game="HOU-PHX", team="HOU", mins=34, exit=0.02,
                 r={"2pa": 11.4, "3pa": 1.3, "fta": 4.8, "ftp": .70, "2p": .56, "3p": .30,
                    "reb": 6.7, "ast": 3.2, "stl": 1.2, "blk": .8, "tov": 2.2}, opp=1.03),   # PHX w/o Mark Williams
    "Dybantsa": dict(game="NYK-WAS", team="WAS", mins=34, exit=0.02,
                     r={"2pa": 10.0, "3pa": 4.3, "fta": 5.0, "ftp": .75, "2p": .49, "3p": .284,
                        "reb": 7.1, "ast": 3.1, "stl": 1.1, "blk": .4, "tov": 2.6}, opp=1.0),
    "KAT": dict(game="NYK-WAS", team="NYK", mins=31, exit=0.04,                              # back from Achilles soreness
                r={"2pa": 9.0, "3pa": 6.0, "fta": 5.0, "ftp": .83, "2p": .58, "3p": .38,
                   "reb": 11.5, "ast": 4.3 * 31 / 33, "stl": .8, "blk": .6, "tov": 2.8}, opp=1.03),  # WAS weak D
    "Bridges": dict(game="NYK-WAS", team="NYK", mins=29, exit=0.015,
                    r={"2pa": 5.0, "3pa": 4.2, "fta": 1.3, "ftp": .80, "2p": .54, "3p": .36,
                       "reb": 3.8, "ast": 2.4, "stl": 1.15, "blk": .5, "tov": 1.2}, opp=1.03,
                    anunoby_out_p=0.5),
    "Franz": dict(game="CLE-ORL", team="ORL", mins=36, exit=0.015,
                  r={"2pa": 14.6, "3pa": 5.0, "fta": 6.5, "ftp": .82, "2p": .52, "3p": .30,
                     "reb": 6.5, "ast": 6.5, "stl": 1.0, "blk": .4, "tov": 2.6}, opp=1.02),  # Mobley out
    "SGA": dict(game="LAL-OKC", team="OKC", mins=34.5, exit=0.025,                           # back/neck history
                r={"2pa": 17.6, "3pa": 6.6, "fta": 8.5, "ftp": .89, "2p": .54, "3p": .37,
                   "reb": 4.0, "ast": 4.9, "stl": 1.4, "blk": .8, "tov": 2.3}, opp=1.0),
}

PLAN = (0.77, 0.73, 0.77, 0.75)  # quarter share for a starter, scaled so a close game returns his season minutes after fouls/exits


def fantasy(s):
    return s["pts"] + 1.2 * s["reb"] + 1.5 * s["ast"] + 3 * s["stl"] + 3 * s["blk"] - s["tov"]


def poss_pts(rng, ppp):
    sc = ppp / 1.12
    r = rng.random()
    if r < 0.12 * sc:
        return 3
    if r < 0.48 * sc:
        return 2
    if r < 0.52 * sc:
        return 1
    return 0


def sim_game(rng, gkey, players):
    fav, dog, spread, total, pace0 = GAMES[gkey]
    pace = rng.gauss(pace0, 3.5)
    ppp = {fav: (total + spread) / 2 / pace0 * math.exp(rng.gauss(0, .06)),
           dog: (total - spread) / 2 / pace0 * math.exp(rng.gauss(0, .06))}
    st = {}
    for name in players:
        P = PLAYERS[name]
        mult = 1.0
        if "anunoby_out_p" in P and rng.random() < P["anunoby_out_p"]:
            mult = 1.10
            st[name + "_mins_bonus"] = 3
        st[name] = dict(pts=0, reb=0, ast=0, stl=0, blk=0, tov=0, **{"2pa": 0, "3pa": 0}, mins=0.0, fouls=0,
                        use=math.exp(rng.gauss(0, .15)) * mult, shoot=rng.gauss(1, .07),
                        form=rng.gammavariate(8, 1 / 8),
                        stint=rng.gauss(1, .06), out_t=(rng.uniform(0, 48) if rng.random() < P["exit"] else 99))
    # final scores: bivariate normal (SD 11, rho .35) -> realistic margin SD ~12.5; possession-level path is a
    # Brownian bridge from 0 to that final, so the in-game margin (blowout benching) evolves realistically.
    per_q = max(int(round(pace / 4)), 20)
    nposs = per_q * 4
    z1, z2 = rng.gauss(0, 1), rng.gauss(0, 1)
    final = {fav: (total + spread) / 2 + 11 * z1,
             dog: (total - spread) / 2 + 11 * (0.35 * z1 + math.sqrt(1 - .35 ** 2) * z2)}
    path = {}
    for tm in (fav, dog):
        w, acc = [0.0], 0.0
        for _ in range(nposs):
            acc += rng.gauss(0, 10 / math.sqrt(nposs))
            w.append(acc)
        path[tm] = [final[tm] * j / nposs + w[j] - j / nposs * w[-1] for j in range(nposs + 1)]
    score = {fav: 0, dog: 0}
    j = 0
    for q in range(4):
        dt = 12 / (2 * per_q)
        for i in range(per_q):
            for off in (fav, dog):
                t = q * 12 + i * 2 * dt + (dt if off == dog else 0)
                left = 48 - t
                margin = abs(score[fav] - score[dog])
                for name in players:
                    P, s = PLAYERS[name], st[name]
                    mins = P["mins"] + st.get(name + "_mins_bonus", 0)
                    share = min(PLAN[q] * mins / 34.5 * s["stint"], 1.0)
                    # on-floor: first part of the quarter and the closing part (starter pattern)
                    frac = (i + 0.5) / per_q
                    on = frac < share * 0.62 or frac > 1 - share * 0.38
                    if t >= s["out_t"] or s["fouls"] >= 6:
                        on = False
                    if (q == 0 and s["fouls"] >= 2) or (q == 1 and s["fouls"] >= 3) or (q == 3 and s["fouls"] >= 5 and left > 4):
                        on = False
                    if q == 3 and ((margin >= 20 and left <= 8) or (margin >= 15 and left <= 4) or (margin >= 26 and left <= 11)):
                        on = False
                    if not on:
                        continue
                    s["mins"] += dt
                    if rng.random() < 2.6 / 36 * dt:
                        s["fouls"] += 1
                    k = 1 / (P["mins"] / 48 * pace0)       # per on-floor team possession
                    r = P["r"]
                    if off == P["team"]:
                        u = s["use"] * P["opp"] * k
                        x = rng.random()
                        a2, a3, af = r["2pa"] * u, r["3pa"] * u, r["fta"] / 2.2 * u
                        if x < a2:
                            s["2pa"] += 1
                            if rng.random() < r["2p"] * s["shoot"]:
                                s["pts"] += 2
                        elif x < a2 + a3:
                            s["3pa"] += 1
                            if rng.random() < r["3p"] * s["shoot"]:
                                s["pts"] += 3
                        elif x < a2 + a3 + af:
                            s["pts"] += sum(rng.random() < r["ftp"] for _ in range(2))
                        elif x < a2 + a3 + af + r["tov"] * u:
                            s["tov"] += 1
                        if rng.random() < r["ast"] * k * s["form"] * P["opp"]:
                            s["ast"] += 1
                    if rng.random() < r["reb"] / 2 * k * s["form"]:
                        s["reb"] += 1
                    if off != P["team"]:
                        if rng.random() < r["stl"] * k:
                            s["stl"] += 1
                        if rng.random() < r["blk"] * k:
                            s["blk"] += 1
            j += 1
            score = {fav: path[fav][j], dog: path[dog][j]}
    return st, score


PROPS = [  # (label, player, stat fn, line)
    ("Amen More 16.5 pts (goblin)", "Amen", lambda s: s["pts"], 16.5),
    ("Dybantsa More 10 2PA", "Dybantsa", lambda s: s["2pa"], 10),
    ("KAT More 3.5 ast (goblin)", "KAT", lambda s: s["ast"], 3.5),
    ("Bridges More 24 fantasy", "Bridges", fantasy, 24),
    ("Franz More 14.5 2PA", "Franz", lambda s: s["2pa"], 14.5),
    ("SGA More 17 2PA", "SGA", lambda s: s["2pa"], 17),
]


def main():
    rng = random.Random(1206)
    res = {p[0]: [] for p in PROPS}
    means = {}
    by_game = {}
    for name, P in PLAYERS.items():
        by_game.setdefault(P["game"], []).append(name)
    for _ in range(N):
        out = {}
        for g, names in by_game.items():
            st, _ = sim_game(rng, g, names)
            out.update(st)
        for label, pl, fn, line in PROPS:
            v = fn(out[pl])
            res[label].append(v)
            means.setdefault(pl, []).append((out[pl]["mins"], out[pl]["pts"], out[pl]["2pa"], out[pl]["ast"], fantasy(out[pl])))
    probs = []
    for label, pl, fn, line in PROPS:
        v = res[label]
        over = sum(x > line for x in v) / N
        push = sum(abs(x - line) < 1e-9 for x in v) / N
        m = means[pl]
        avg = [sum(c) / len(m) for c in zip(*m)]
        print(f"{label:30s} mean {sum(v) / N:5.1f}  Over {over:5.1%}  push {push:4.1%}   "
              f"(min {avg[0]:.1f}, pts {avg[1]:.1f}, 2PA {avg[2]:.1f}, ast {avg[3]:.1f}, FS {avg[4]:.1f})")
        probs.append((label, over, push))
    return probs


if __name__ == "__main__":
    main()
