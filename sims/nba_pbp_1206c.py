"""Dec 6 slip #3 (all goblins), neutral model, same possession engine."""
import random, sys
sys.path.insert(0, __file__.rsplit("/sims/", 1)[0])
import sims.nba_pbp_1206b as b
m = b.m
P = m.PLAYERS
# Sengun: 22.1 pts / 8.9 reb / 7.2 ast season, last 5: 27, 21, 23, 20, 19; PHX w/o Mark Williams (C)
P["Sengun"] = dict(game="HOU-PHX", team="HOU", mins=33, exit=0.015,
                   r={"2pa": 14.0, "3pa": 2.5, "fta": 5.5, "ftp": .72, "2p": .56, "3p": .33,
                      "reb": 8.9, "ast": 7.2, "stl": 1.2, "blk": .8, "tov": 3.0}, opp=1.04)
P.pop("Amen")
m.PROPS[:] = [
    ("Sengun More 18.5 pts (goblin)", "Sengun", lambda s: s["pts"], 18.5),
    ("KAT More 2.5 ast (goblin)", "KAT", lambda s: s["ast"], 2.5),
    ("Bridges More 19 FS (goblin)", "Bridges", m.fantasy, 19),
    ("Harden More 16.5 pts (goblin)", "Harden", lambda s: s["pts"], 16.5),
    ("Luka More 6.5 ast (goblin)", "Luka", lambda s: s["ast"], 6.5),
]
if __name__ == "__main__":
    m.main()
    rng = random.Random(8); N = 15000; by = {}
    for n, p in P.items(): by.setdefault(p["game"], []).append(n)
    from collections import Counter
    c = Counter()
    for _ in range(N):
        out = {}
        for g, names in by.items(): out.update(m.sim_game(rng, g, names)[0])
        c[sum(fn(out[pl]) > line for _, pl, fn, line in m.PROPS)] += 1
    print("hits distribution:", {k: f"{v / N:.1%}" for k, v in sorted(c.items(), reverse=True)})
