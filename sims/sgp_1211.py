"""NBA Cup final Dec 11 2026, Spurs vs Celtics (neutral, SAS -2.5, total 213.5).
SGP: Wembanyama 25+, Tatum 20+, Castle 15+.  Same possession engine as nba_pbp_1206.py (shared game script)."""
import random, sys
sys.path.insert(0, __file__.rsplit("/sims/", 1)[0])
import sims.nba_pbp_1206 as m

m.GAMES.clear(); m.GAMES["SAS-BOS"] = ("SAS", "BOS", 2.5, 213.5, 97)
m.PLAYERS.clear()
m.PLAYERS.update({
    # 31.6 ppg season, last 5 ~34.8; questionable (left knee contusion) but says he'll play -> slightly fewer mins, more exit risk
    "Wemby": dict(game="SAS-BOS", team="SAS", mins=32.5, exit=0.06,
                  r={"2pa": 14.0, "3pa": 7.5, "fta": 8.0, "ftp": .82, "2p": .58, "3p": .36,
                     "reb": 11.5, "ast": 3.5, "stl": 1.0, "blk": 3.5, "tov": 3.2}, opp=0.97),
    # 26.4 ppg, 34.7 min, 42.6 FG / 32.3 3P (post-Achilles efficiency dips late); vs Wemby rim protection
    "Tatum": dict(game="SAS-BOS", team="BOS", mins=35.5, exit=0.01,
                  r={"2pa": 12.0, "3pa": 8.5, "fta": 6.5, "ftp": .85, "2p": .50, "3p": .323,
                     "reb": 6.9, "ast": 6.9, "stl": 1.0, "blk": .6, "tov": 2.8}, opp=0.97),
    # 17.6 season, last 5: 20, 14, 27, 17, 26; Harper questionable -> a bit more on-ball
    "Castle": dict(game="SAS-BOS", team="SAS", mins=32.5, exit=0.015,
                   r={"2pa": 10.0, "3pa": 3.6, "fta": 6.0, "ftp": .78, "2p": .52, "3p": .33,
                      "reb": 5.0, "ast": 6.5, "stl": 1.1, "blk": .4, "tov": 2.8}, opp=1.0),
})
legs = [("Wemby", 24.5), ("Tatum", 19.5), ("Castle", 14.5)]
if __name__ == "__main__":
    rng = random.Random(1211); N = 30000
    hits = {p: 0 for p, _ in legs}; allh = 0; pts = {p: [] for p, _ in legs}
    for _ in range(N):
        st, _ = m.sim_game(rng, "SAS-BOS", [p for p, _ in legs])
        ok = True
        for p, line in legs:
            pts[p].append(st[p]["pts"])
            if st[p]["pts"] > line: hits[p] += 1
            else: ok = False
        allh += ok
    for p, line in legs:
        v = sorted(pts[p])
        print(f"{p}: mean {sum(v)/N:.1f}, median {v[N//2]}, P({int(line+0.5)}+) {hits[p]/N:.1%}")
    ind = 1
    for p, _ in legs: ind *= hits[p] / N
    print(f"ALL THREE: {allh/N:.1%}   (if independent: {ind:.1%})")
