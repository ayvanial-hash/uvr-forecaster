import json
import math
import os


def _slope_of(values):
    """Log-linear regression slope of log(1+x) over the given values."""
    n = len(values)
    if n < 4:
        return 0.3
    xs = list(range(n))
    ys = [math.log1p(v) for v in values]
    mean_x = sum(xs) / n
    mean_y = sum(ys) / n
    numerator = sum((xs[i] - mean_x) * (ys[i] - mean_y) for i in range(n))
    denominator = sum((x - mean_x) ** 2 for x in xs)
    if denominator == 0:
        return 0.0
    return numerator / denominator


def compute_forecast(snapshot):
    games = snapshot["games"]

    # Platform drift: mean(last 3 daily sums) / mean(first 3 daily sums).
    total_first = sum(sum(game["daily_visits"][:3]) for game in games)
    total_last = sum(sum(game["daily_visits"][-3:]) for game in games)
    if total_first == 0:
        drift = float("inf") if total_last > 0 else 1.0
    else:
        drift = total_last / total_first

    if drift < 1.09:
        return []

    scored = []
    for game in games:
        visits = game["visits"]
        if not (visits < 25000):
            continue

        daily = game["daily_visits"]
        last3 = sum(daily[-3:]) / 3.0
        recent = daily[-7:]
        r7 = (sum(recent) / len(recent)) if recent else 0.0

        tail = [value for value in daily[-10:] if value > 0]
        if len(tail) < 4:
            slope = 0.3
        else:
            slope = _slope_of(tail)

        if last3 != 0:
            fade = max(daily) / last3
        else:
            fade = 0.0 if max(daily) == 0 else float("inf")

        favorites = game["favorites"]
        fav_r = favorites / visits if visits else 0.0
        sess = game["avg_session_min"]

        days_alive = sum(1 for value in daily if value > 0)
        live_window = min(len(daily), game.get("days_since_release", len(daily)))

        base = 0.6 * last3 + 0.4 * r7
        lam = max(-0.03, min(0.06, 0.7 * (math.exp(slope) - 1)))
        projected = visits + sum(base * math.exp(lam * t) for t in range(1, 31))

        if fade > 2:
            projected *= max(0.4, 1.0 / math.sqrt(fade))

        projected *= 1.0 + 0.6 * min(3.0 * fav_r, 1.0) + 0.3 * min(sess / 30.0, 1.0)

        if days_alive <= 6 and live_window <= 8:
            projected *= 1.3

        if drift < 1.4:
            projected *= max(0.8, min(1.5, drift))
        else:
            projected *= max(1.0, min(1.8, drift))

        scored.append((game["id"], projected))

    scored.sort(key=lambda item: item[1], reverse=True)

    if drift < 1.28:
        k = 4
    elif drift < 1.50:
        k = 5
    else:
        k = 10

    return [game_id for game_id, _ in scored[:k]]


def main():
    os.makedirs("/output", exist_ok=True)
    for filename in sorted(os.listdir("/input")):
        if not filename.endswith(".in"):
            continue
        cid = filename[:-3]
        with open(os.path.join("/input", filename), "r", encoding="utf-8") as handle:
            line = handle.readline().strip()
        if not line:
            continue
        snapshot = json.loads(line)
        result = compute_forecast(snapshot)
        with open(os.path.join("/output", cid + ".out"), "w", encoding="utf-8") as handle:
            json.dump(result, handle)
    print("DONE_UVR1")


if __name__ == "__main__":
    main()
