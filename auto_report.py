"""Summarize the observed parts of rear-court singles recordings."""
from collections import Counter
from math import ceil, dist

from tactical_coach import coaching, shot_tactics


def zone(foot, side):
    x, y = foot[:2]
    depth = (y - 6.7) if side == 0 else (6.7 - y)
    if not (.46 <= x <= 5.64 and 0 <= depth <= 6.7):
        return "区外"
    lateral = x if side == 0 else 6.1 - x
    return ("左" if lateral < 3.05 else "右") + ("前" if depth < 6.7/3 else "中" if depth < 13.4/3 else "后")


def build_report(analysis):
    summaries = []
    for section in analysis["segments"]:
        data = section["result"]
        hits = sorted(data.get("hits", []), key=lambda h: h["t"])
        actions, exchanges = shot_tactics(data, hits, section.get("kind") == "rally_candidate")
        shots = [{"t": h["t"], "side": h["player"], "zone": zone(h["foot"], h["player"]),
                  "evidence": h.get("evidence", "player"), **action} for h,action in zip(hits,actions)]
        players = []
        for side in range(2):
            valid = 0
            length = seconds = 0.
            previous = None
            positions = Counter()
            for t, pair in data["samples"]:
                point = pair[side]
                if point is None or point[5]:
                    previous = None
                    continue
                valid += 1
                positions[zone(point, side)] += 1
                if previous:
                    last_t, old = previous
                    gap = t-last_t
                    step = dist(old[:2], point[:2])
                    if 0 < gap <= .55 and step <= 8*gap:
                        length += step
                        seconds += gap
                previous = t, point
            players.append({"valid":valid, "total":len(data["samples"]), "zones":dict(positions),
                            "distance_m":round(length,1) if seconds else None, "tracked_s":round(seconds,1)})
        summaries.append({"start":section["start"], "end":section["end"], "players":players, "shots":shots,
                          "exchanges":exchanges,"ball_points":len(data.get("ball",[])),
                          "frames":max(0, ceil(section["end"] * data["fps"] - 1e-7)
                                       - ceil(section["start"] * data["fps"] - 1e-7))})
    return summaries


def add_report(analysis):
    analysis["report"] = build_report(analysis)
    analysis["coaching"] = coaching(analysis["report"]) if analysis.get("profile") != "positions" else None
    return analysis
