"""Cup final SGP #2: Tatum 20+, Castle 15+, White 3+ ast, White 2+ 3PM (same engine/game as sgp_1211.py)."""
import random, sys
sys.path.insert(0, __file__.rsplit("/sims/", 1)[0])
import sims.sgp_1211 as s
m = s.m
# White: last 5 assists 5, 8, 4, 8, 5 and 3PM 2, 2, 4, 2, 2; blend with ~4.8 ast / 2.5 3PM baseline
m.PLAYERS["White"] = dict(game="SAS-BOS", team="BOS", mins=33.5, exit=0.01,
    r={"2pa": 4.5, "3pa": 7.4, "fta": 2.6, "ftp": .88, "2p": .52, "3p": .355,
       "reb": 4.3, "ast": 5.3, "stl": 1.0, "blk": .9, "tov": 1.6}, opp=0.98)
legs = [("Tatum", lambda x: x["pts"] >= 20), ("Castle", lambda x: x["pts"] >= 15),
        ("White ast", lambda x: x["ast"] >= 3), ("White 3PM", lambda x: x["pts3"] >= 2)]
# engine doesn't store 3PM separately -> wrap to count made threes
_orig_rand = None
rng = random.Random(1212); N = 30000
names = ["Tatum", "Castle", "White"]
cnt = {k: 0 for k, _ in legs}; allh = 0
import math
for _ in range(N):
    st, _ = m.sim_game(rng, "SAS-BOS", names)
    w = st["White"]
    # made threes: binomial on his 3PA at his shooting draw (engine tracks 3PA; reconstruct makes consistently)
    w["pts3"] = sum(rng.random() < m.PLAYERS["White"]["r"]["3p"] * w["shoot"] for _ in range(w["3pa"]))
    vals = {"Tatum": st["Tatum"], "Castle": st["Castle"], "White ast": w, "White 3PM": w}
    ok = True
    for k, f in legs:
        if f(vals[k]): cnt[k] += 1
        else: ok = False
    allh += ok
ind = 1
for k, _ in legs:
    print(f"{k}: {cnt[k]/N:.1%}"); ind *= cnt[k] / N
print(f"ALL FOUR: {allh/N:.1%}  (independent: {ind:.1%})  fair odds +{(1/(allh/N)-1)*100:.0f}")
