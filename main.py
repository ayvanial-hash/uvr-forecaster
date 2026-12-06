import json
import math
import os


def _regression_slope(values):
    n = len(values)
    if n < 4:
        return 0.3
    xs = list(range(n))
    ys = [math.log1p(v) for v in values]
    mean_x = sum(xs) / n
    mean_y = sum(ys) / n
    numerator = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
    denominator = sum((x - mean_x) ** 2 for x in xs)
    if denominator == 0:
        return 0.0
    return numerator / denominator


def compute_forecast(snapshot):
    games = snapshot["games"]

    first_totals = [sum(game["daily_visits"][i] for game in games) for i in range(3)]
    last_totals = [sum(game["daily_visits"][i] for game in games) for i in range(11, 14)]
    first_mean = sum(first_totals) / 3.0
    last_mean = sum(last_totals) / 3.0
    if first_mean == 0:
        drift = float("inf") if last_mean > 0 else 1.0
    else:
        drift = last_mean / first_mean

    if drift < 1.09:
        return []

    scored = []
    for game in games:
        visits = game["visits"]
        if not (visits < 25000):
            continue

        daily = game["daily_visits"]
        last3 = sum(daily[-3:]) / 3.0
        r7 = sum(daily[-7:]) / 7.0

        tail = [v for v in daily[-10:] if v > 0]
        if len(tail) < 4:
            slope = 0.3
        else:
            slope = _regression_slope(tail)

        if last3 != 0:
            fade = max(daily) / last3
        else:
            fade = 0.0 if max(daily) == 0 else float("inf")

        favorites = game["favorites"]
        fav_r = favorites / visits if visits else 0.0
        sess = game["avg_session_min"]
        days_alive = sum(1 for v in daily if v != 0)

        base = 0.6 * last3 + 0.4 * r7
        lam = max(-0.03, min(0.06, 0.7 * (math.exp(slope) - 1)))
        projected = visits + sum(base * math.exp(lam * t) for t in range(1, 31))

        if fade > 2:
            projected *= max(0.4, 1.0 / math.sqrt(fade))

        projected *= 1.0 + 0.6 * min(3.0 * fav_r, 1.0) + 0.3 * min(sess / 30.0, 1.0)

        if drift < 1.4:
            projected *= max(0.8, min(1.5, drift))
        else:
            projected *= max(1.0, min(1.8, drift))

        scored.append((game["id"], projected))

    scored.sort(key=lambda item: item[1], reverse=True)

    if drift < 1.28:
        k = 3
    elif drift < 1.50:
        k = 5
    else:
        k = 10

    return [game_id for game_id, _ in scored[:k]]


def main():
    os.makedirs("/output", exist_ok=True)
    input_dir = "/input"
    if not os.path.isdir(input_dir):
        return
    for filename in sorted(os.listdir(input_dir)):
        if not filename.endswith(".in"):
            continue
        cid = filename[:-3]
        with open(os.path.join(input_dir, filename), "r", encoding="utf-8") as f:
            line = f.readline().strip()
        if not line:
            continue
        snapshot = json.loads(line)
        result = compute_forecast(snapshot)
        with open(os.path.join("/output", cid + ".out"), "w", encoding="utf-8") as f:
            json.dump(result, f)


if __name__ == "__main__":
    main()
    print("DONE_UVR1")
