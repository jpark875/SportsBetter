"""Cup final, every factor: injury scenarios + playoff-style rotation, re-running both SGPs.

Spurs: Harris (out since camp - already in Castle's season numbers), Kornet, Quaintance out;
       Keldon Johnson OUT (new, hurt Dec 8: ~11 FGA/22 min to redistribute);
       Wembanyama questionable (knee contusion, says he'll play) -> plays 85%;
       Harper questionable (ankle, left Dec 8 after 8 min) -> plays 50%, limited if he does.
Final: tight rotations, starters play more (+2.5 min), slower half-court game (total 213.5 already reflects).
If Wemby sits, the market would move to ~BOS -3, total ~210, and Tatum faces no elite rim protector.
"""
import copy, random, sys
sys.path.insert(0, __file__.rsplit("/sims/", 1)[0])
import sims.sgp_1211 as s
m = s.m
BASE = copy.deepcopy(m.PLAYERS)
BASE["White"] = dict(game="SAS-BOS", team="BOS", mins=33.5, exit=0.01,
    r={"2pa": 4.5, "3pa": 7.4, "fta": 2.6, "ftp": .88, "2p": .52, "3p": .355,
       "reb": 4.3, "ast": 5.3, "stl": 1.0, "blk": .9, "tov": 1.6}, opp=0.98)


def setup(rng):
    P = copy.deepcopy(BASE)
    wemby = rng.random() < 0.85
    harper = rng.random() < 0.50
    # final rotation: starters +2.5 min
    def add_min(k, extra):
        # engine rates are per game at P[k]["mins"]; scale them so extra minutes add real volume
        old = P[k]["mins"]; P[k]["mins"] = old + extra
        for st in ("2pa", "3pa", "fta", "reb", "ast", "stl", "blk", "tov"):
            P[k]["r"][st] *= (old + extra) / old
    for k in ("Tatum", "White", "Castle", "Wemby"):
        add_min(k, 2.5)
    # Keldon out: his shots spread around; Castle's share ~ +5% usage
    use_c = 1.05
    if not harper:
        add_min("Castle", 2.0); use_c *= 1.06
    if not wemby:
        use_c *= 1.15
        P["Tatum"]["opp"] = 1.04; P["White"]["opp"] = 1.03
        m.GAMES["SAS-BOS"] = ("BOS", "SAS", 3.0, 210.0, 97)
    else:
        m.GAMES["SAS-BOS"] = ("SAS", "BOS", 2.5, 213.5, 97)
    for k in ("2pa", "3pa", "fta", "ast", "tov"):
        P["Castle"]["r"][k] *= use_c
    m.PLAYERS.clear(); m.PLAYERS.update(P)
    return wemby, harper


def run(N=30000):
    rng = random.Random(77)
    c = dict(castle=0, tatum=0, wemby=0, wemby_n=0, ast=0, th=0, sgp1=0, sgp1_n=0, sgp2=0)
    cast_pts, by = [], {}
    for _ in range(N):
        wemby, harper = setup(rng)
        names = ["Tatum", "Castle", "White"] + (["Wemby"] if wemby else [])
        st, _ = m.sim_game(rng, "SAS-BOS", names)
        w = st["White"]
        w3 = sum(rng.random() < m.PLAYERS["White"]["r"]["3p"] * w["shoot"] for _ in range(w["3pa"]))
        t, ca = st["Tatum"]["pts"] >= 20, st["Castle"]["pts"] >= 15
        cast_pts.append(st["Castle"]["pts"])
        by.setdefault((wemby, harper), []).append(st["Castle"]["pts"])
        c["tatum"] += t; c["castle"] += ca; c["ast"] += w["ast"] >= 3; c["th"] += w3 >= 2
        c["sgp2"] += t and ca and w["ast"] >= 3 and w3 >= 2
        if wemby:
            wb = st["Wemby"]["pts"] >= 25
            c["wemby"] += wb; c["wemby_n"] += 1
            c["sgp1"] += wb and t and ca; c["sgp1_n"] += 1
    v = sorted(cast_pts)
    print(f"Castle: mean {sum(v)/N:.1f}, median {v[N//2]}, 15+ {c['castle']/N:.1%}")
    for (wb, hp), lst in sorted(by.items(), reverse=True):
        print(f"   Wemby {'in ' if wb else 'OUT'} / Harper {'in ' if hp else 'OUT'}: {len(lst)/N:4.0%} of sims, "
              f"Castle avg {sum(lst)/len(lst):.1f}, 15+ {sum(x>=15 for x in lst)/len(lst):.0%}")
    print(f"Tatum 20+ {c['tatum']/N:.1%} | White 3+ ast {c['ast']/N:.1%} | White 2+ 3PM {c['th']/N:.1%} | "
          f"Wemby 25+ (when he plays) {c['wemby']/c['wemby_n']:.1%}")
    p1 = c["sgp1"] / c["sgp1_n"]; p2 = c["sgp2"] / N
    print(f"\nSGP #1 Wemby 25+ / Tatum 20+ / Castle 15+ (Wemby plays; if he sits the leg usually voids): {p1:.1%}  fair +{(1/p1-1)*100:.0f}")
    print(f"SGP #2 Tatum 20+ / Castle 15+ / White 3+ ast / White 2+ 3PM: {p2:.1%}  fair +{(1/p2-1)*100:.0f}")


if __name__ == "__main__":
    run()
