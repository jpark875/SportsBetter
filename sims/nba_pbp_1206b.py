"""Dec 6 slip #2, neutral model (same possession engine as nba_pbp_1206.py; no harsh stress factors).
Neutral = season/recent blend rates, market spread/total, standard rotation, foul/blowout/exit at normal rates."""
import random, sys
sys.path.insert(0, __file__.rsplit("/sims/", 1)[0])
import sims.nba_pbp_1206 as m

P = m.PLAYERS
# Bridges: blend season (9.6/3.7/2.5/1.0) and last-6 (11.3/3.8/2.3/1.3); Anunoby questionable (50%: +2 min, +6% use)
P["Bridges"] = dict(game="NYK-WAS", team="NYK", mins=29, exit=0.015,
                    r={"2pa": 4.6, "3pa": 4.0, "fta": 1.2, "ftp": .80, "2p": .54, "3p": .36,
                       "reb": 3.75, "ast": 2.4, "stl": 1.15, "blk": .5, "tov": 1.2}, opp=1.02, anunoby_out_p=0.5)
# Harden (CLE): 19.1 pts / 6.3 ast / 4.6 reb; back from illness (32 min Dec 3); Mobley out (+use), ORL good D (-)
P["Harden"] = dict(game="CLE-ORL", team="CLE", mins=33, exit=0.02,
                   r={"2pa": 5.5, "3pa": 7.5, "fta": 6.5, "ftp": .87, "2p": .50, "3p": .36,
                      "reb": 4.6, "ast": 6.3, "stl": 1.2, "blk": .5, "tov": 3.4}, opp=1.0)
# Luka (LAL @ OKC): ~38.8 pts, assists 7.7 (season to mid-Nov) / 8.4 (last 5) -> 8.1; OKC w/o J-Dub, Chet, Wallace
P["Luka"] = dict(game="LAL-OKC", team="LAL", mins=36, exit=0.015,
                 r={"2pa": 14.0, "3pa": 11.0, "fta": 10.5, "ftp": .78, "2p": .56, "3p": .37,
                    "reb": 7.5, "ast": 8.1, "stl": 1.6, "blk": .5, "tov": 4.0}, opp=1.0)
for k in ("Dybantsa", "Franz", "SGA"):
    P.pop(k)
m.PROPS[:] = [
    ("Amen More 16.5 pts (goblin)", "Amen", lambda s: s["pts"], 16.5),
    ("KAT More 3.5 ast (goblin)", "KAT", lambda s: s["ast"], 3.5),
    ("Bridges More 19 FS (goblin)", "Bridges", m.fantasy, 19),
    ("Harden More 16.5 pts (goblin)", "Harden", lambda s: s["pts"], 16.5),
    ("Luka More 7.5 ast (demon)", "Luka", lambda s: s["ast"], 7.5),
]
m.N = 30000
if __name__ == "__main__":
    probs = m.main()
    # joint (same-game correlation kept): rerun quickly
    rng = random.Random(7); N = 15000; by = {}
    for n, p in P.items(): by.setdefault(p["game"], []).append(n)
    from collections import Counter
    c = Counter()
    for _ in range(N):
        out = {}
        for g, names in by.items(): out.update(m.sim_game(rng, g, names)[0])
        c[sum(fn(out[pl]) > line for _, pl, fn, line in m.PROPS)] += 1
    print("hits distribution:", {k: f"{v / N:.1%}" for k, v in sorted(c.items(), reverse=True)})
