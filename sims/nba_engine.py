"""Team-linked NBA player simulator (rebuild of the engine used all season).

Game:    team scores ~ bivariate normal (SD 11 each, rho 0.35) around the spread / total; ties go to OT (+~11 each).
Minutes: N(tonight, 3) - blowout cut (0.45 per point of margin beyond 14, 0.55 for a back-to-back team, max 12)
         + 4 per OT; 1% very-early exit (x0.1-0.4) and a player-specific exit chance (x0.5-0.85).
Volume:  production scales with minutes / normal minutes and with the team's simulated score (env = score / 114).
Rates:   season line shrunk toward a prior: w = g / (g + 6) (g / (g + 3) for a new team / role).
Points:  split into threes / twos / free throws, each Poisson, with a game usage draw (lognormal 0.12) and
         a shooting-night draw (N(1, 0.05)). Rebounds and assists: Poisson-Gamma (form draw).
Back-to-back team: x0.98 production.

Player tuple: (team, season (p, r, a), games, new_role, prior (p, r, a), opp (p, r, a),
               3PM per game, max share of points from threes, FT share of points, normal minutes, tonight minutes, exit p)
"""
import math
import random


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


def gamma_form(rng, shape=8.0):
    return rng.gammavariate(shape, 1 / shape)


def shrink(season, prior, g, new):
    w = g / (g + 3) if new else g / (g + 6)
    return [w * s + (1 - w) * p for s, p in zip(season, prior)]


def score(rng, spread, total):
    z1, z2 = rng.gauss(0, 1), rng.gauss(0, 1)
    f = round((total + spread) / 2 + 11 * z1)
    d = round((total - spread) / 2 + 11 * (0.35 * z1 + math.sqrt(1 - 0.35 ** 2) * z2))
    ot = 0
    while f == d:
        ot += 1
        f += round(rng.gauss(11, 3.5)); d += round(rng.gauss(11, 3.5))
    return f, d, ot


def run(G, seed, spread, n=50000):
    rng = random.Random(seed)
    rows = []
    base = {name: shrink(p[1], p[4], p[2], p[3]) for name, p in G["players"].items()}
    for _ in range(n):
        fav, dog, ot = score(rng, spread, G["total"])
        margin = abs(fav - dog)
        row = {"FAV": fav, "DOG": dog, "OT": ot}
        for name, (team, season, g, new, prior, opp, tpm, cap, fts, mpg, tmin, ex) in G["players"].items():
            b2b = G.get("b2b") == team
            cut = 0.55 if b2b else 0.45
            m = rng.gauss(tmin, 3.0) - min(12, max(0, margin - 14) * cut) + 4 * ot
            if rng.random() < 0.01:
                m *= rng.uniform(0.1, 0.4)
            elif rng.random() < ex:
                m *= rng.uniform(0.5, 0.85)
            m = max(m, 0.0)
            sc = m / mpg
            tscore = fav if team == G["fav"] else dog
            env = tscore / 114
            tired = 0.98 if b2b else 1.0
            bp, br, ba = base[name]
            use = math.exp(rng.gauss(0, 0.12)) * sc
            shoot = rng.gauss(1.0, 0.05)
            mu = bp * env * opp[0] * tired
            t3 = min(tpm, mu / 3 * cap)
            ftm = mu * fts
            two = max(mu - 3 * t3 - ftm, 0) / 2
            m3 = poisson(rng, t3 * use * shoot)
            pts = 3 * m3 + 2 * poisson(rng, two * use * shoot) + poisson(rng, ftm * use)
            reb = poisson(rng, br * ((fav + dog) / 228) * opp[1] * tired * sc * gamma_form(rng))
            ast = poisson(rng, ba * env * opp[2] * tired * sc * gamma_form(rng))
            row[name] = (pts, reb, ast, m3, m)
        rows.append(row)
    return rows
