"""Mon Dec 7 2026 - checking a tout's three picks (Hield 15+, Toppin 10+, Randle 20+), neutral model,
same possession engine as nba_pbp_1206.py."""
import random, sys
sys.path.insert(0, __file__.rsplit("/sims/", 1)[0])
import sims.nba_pbp_1206 as m

m.GAMES.clear()
m.GAMES.update({
    "CHI-BKN": ("CHI", "BKN", 3.5, 224.0, 99),     # total not found in sources: assumed 224
    "IND-MIA": ("IND", "MIA", 1.5, 235.5, 103),
})
m.PLAYERS.clear()
m.PLAYERS.update({
    # Hield: starting since Powell (hamstring, doubtful) went down Nov 20: 33, ~16, 9, 19, 6, 17 (~16.7)
    "Hield": dict(game="CHI-BKN", team="CHI", mins=28.5, exit=0.015,
                  r={"2pa": 4.0, "3pa": 9.0, "fta": 1.2, "ftp": .85, "2p": .50, "3p": .38,
                     "reb": 3.2, "ast": 2.0, "stl": .9, "blk": .3, "tov": 1.2}, opp=1.03),
    # Randle (BKN): 21.9 season, last 5: 28, 21, 28, 20, 18; last 10 24.3; Traore (hamstring) out -> more usage
    "Randle": dict(game="CHI-BKN", team="BKN", mins=33.5, exit=0.015,
                   r={"2pa": 11.0, "3pa": 4.5, "fta": 6.0, "ftp": .80, "2p": .52, "3p": .35,
                      "reb": 7.0, "ast": 4.6, "stl": .7, "blk": .3, "tov": 2.8}, opp=1.07),
    # Toppin: 11.3 pts in 20.4 min; Quenton Jackson out (+~1 min); 235.5 total, fastest pace on the slate
    "Toppin": dict(game="IND-MIA", team="IND", mins=21.5, exit=0.015,
                   r={"2pa": 5.5, "3pa": 2.5, "fta": 1.6, "ftp": .75, "2p": .62, "3p": .36,
                      "reb": 4.1, "ast": 1.4, "stl": .6, "blk": .4, "tov": .9}, opp=1.04),
})
m.PROPS[:] = [
    ("Hield 15+ pts", "Hield", lambda s: s["pts"], 14.5),
    ("Toppin 10+ pts", "Toppin", lambda s: s["pts"], 9.5),
    ("Randle 20+ pts", "Randle", lambda s: s["pts"], 19.5),
]
_orig = m.sim_game
def sim_game(rng, g, names):
    # Powell doubtful: ~15% he plays -> Hield back to ~22 min role
    save = m.PLAYERS["Hield"]["mins"]
    if "Hield" in names and rng.random() < 0.15:
        m.PLAYERS["Hield"]["mins"] = 22
    try:
        return _orig(rng, g, names)
    finally:
        m.PLAYERS["Hield"]["mins"] = save
m.sim_game = sim_game
m.N = 30000
if __name__ == "__main__":
    m.main()
    rng = random.Random(3); N = 15000; c = [0, 0, 0, 0]
    for _ in range(N):
        out = {}
        out.update(m.sim_game(rng, "CHI-BKN", ["Hield", "Randle"])[0]); out.update(m.sim_game(rng, "IND-MIA", ["Toppin"])[0])
        c[sum(fn(out[pl]) > line for _, pl, fn, line in m.PROPS)] += 1
    print("all 3 hit:", f"{c[3] / N:.1%}", " exactly 2:", f"{c[2] / N:.1%}")
