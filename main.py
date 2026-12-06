import json
import math
import os


def platform_drift(games):
    """Compute platform-wide drift from aggregate daily visits."""
    if not games:
        return 1.0
    n = min(len(g["daily_visits"]) for g in games)
    totals = [0.0] * n
    for game in games:
        daily = game["daily_visits"]
        for i in range(n):
            totals[i] += daily[i]
    first_mean = sum(totals[:3]) / 3.0
    last_mean = sum(totals[-3:]) / 3.0
    if first_mean == 0:
        return 1.0
    return last_mean / first_mean


def nonzero_tail_slope(daily):
    """Estimate log-linear slope over nonzero tail values."""
    tail = daily[-10:]
    seg = [x for x in tail if x != 0]
    if len(seg) < 4:
        return 0.3
    xs = list(range(len(seg)))
    ys = [math.log1p(x) for x in seg]
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((xs[i] - mx) * (ys[i] - my) for i in range(n))
    den = sum((xs[i] - mx) ** 2 for i in range(n))
    if den == 0:
        return 0.0
    return num / den


def project_game(game, drift):
    """Project a game's visits 30 days ahead."""
    daily = game["daily_visits"]
    visits = game["visits"]
    last3 = sum(daily[-3:]) / 3.0
    recent7 = daily[-7:]
    r7 = sum(recent7) / len(recent7) if recent7 else 0.0
    slope = nonzero_tail_slope(daily)
    fade = (max(daily) / last3) if last3 != 0 else 0.0
    fav_r = (game["favorites"] / visits) if visits != 0 else 0.0
    sess = game["avg_session_min"]
    days_alive = sum(1 for x in daily if x != 0)

    base = 0.6 * last3 + 0.4 * r7
    lam = 0.7 * (math.exp(slope) - 1)
    lam = max(-0.03, min(0.06, lam))

    projected = float(visits)
    for t in range(1, 31):
        projected += base * math.exp(lam * t)

    if fade > 2:
        projected *= max(0.4, 1.0 / math.sqrt(fade))

    projected *= (1.0 + 0.6 * min(3.0 * fav_r, 1.0) + 0.3 * min(sess / 30.0, 1.0))

    if drift < 1.4:
        projected *= max(0.8, min(1.5, drift))
    else:
        projected *= max(1.0, min(1.8, drift))

    if days_alive <= 6 and game["days_since_release"] <= 8:
        projected *= 1.35

    return projected


def main():
    """Read snapshots, rank eligible games, and write outputs."""
    os.makedirs("/output", exist_ok=True)
    for name in sorted(os.listdir("/input")):
        if not name.endswith(".in"):
            continue
        path = os.path.join("/input", name)
        with open(path, "r", encoding="utf-8") as f:
            snapshot = json.load(f)
        games = snapshot["games"]
        drift = platform_drift(games)

        if drift < 1.09:
            result = []
        else:
            scored = []
            for game in games:
                if game["visits"] >= 25000:
                    continue
                score = project_game(game, drift)
                scored.append((score, game["id"]))
            scored.sort(key=lambda x: (-x[0], x[1]))
            if drift < 1.28:
                k = 4
            elif drift < 1.50:
                k = 5
            else:
                k = 10
            result = [gid for _, gid in scored[:k]]

        cid = name[:-3]
        out_path = os.path.join("/output", cid + ".out")
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(result, f)


if __name__ == "__main__":
    main()
