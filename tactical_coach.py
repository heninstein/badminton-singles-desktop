
"""Tactical evidence from consecutive contacts, player pose and visible shuttle flight."""
from bisect import bisect_left, bisect_right
from collections import Counter
from heapq import nlargest
from math import dist
from statistics import median

COACH_SOURCE = "https://sfbadminton.tenniscity.org/wp-content/uploads/sites/29/2020/03/bwf_coach_education_coaches_manual_l1-2nd-edition-midres.pdf#page=160"


def depth(foot, side):
    return (6.7-foot[1]) if side else (foot[1]-6.7)


def nearest_player(samples, times, side, t, *, pose=False):
    nearby = samples[bisect_left(times, t-.20):bisect_right(times, t+.20)]
    points = [(abs(ts-t), players[side]) for ts, players in nearby if players[side]
              and not players[side][5] and (not pose or players[side][6] and players[side][6][0])]
    return min(points, key=lambda row: row[0])[1] if points else None


def contact_height(hit, person):
    if not person or not hit.get("pixel") or hit.get("evidence") == "flight_interpolated":
        return None
    head = person[6][0][1]
    height = person[3]-head
    if height < 22 or abs(hit["pixel"][0]-person[2]) > height*1.22:
        return None
    return (person[3]-hit["pixel"][1])/height


def flight_evidence(ball, times, a, b, fps, height):
    elapsed = b["t"]-a["t"]
    if a["player"] == b["player"] or not .29 <= elapsed <= 2.4:
        return None
    if not a.get("pixel") or not b.get("pixel") or "flight_interpolated" in (a.get("evidence"), b.get("evidence")):
        return None
    window = ball[bisect_left(times, a["t"]-.002):bisect_right(times, b["t"]+.002)]
    if (len(window) < max(7, .68*elapsed*fps)
            or window[0][0]-a["t"] > .11 or b["t"]-window[-1][0] > .11
            or max(q[0]-p[0] for p, q in zip(window, window[1:])) > .21):
        return None
    # Use the chord between measured contacts to remove the first-order view slope.
    # Require at least two frames to support the inferred arc height.
    arc = nlargest(2, (a["pixel"][1]+(b["pixel"][1]-a["pixel"][1])*((p[0]-a["t"])/elapsed)-p[2]
                       for p in window))[-1] / height
    return elapsed, max(0., arc)


def classify(hit, next_hit, level, next_level, flight):
    if level is None:
        return "动作未判定", "触球附近的骨架或球点不足"
    posture = "头上击球" if level >= 1.10 else "低位击球" if level <= .88 else "身前击球"
    if not flight:
        return posture, "触球相对头部高度可见，后续飞行证据不足"
    elapsed, arc = flight
    start = depth(hit["foot"], hit["player"])
    end = depth(next_hit["foot"], next_hit["player"])
    if level >= 1.10 and arc >= .12 and elapsed >= .82 and end >= 3.25:
        return "高远球候选", "头上触球后形成高弧线，对手下一次触球在较深位置"
    if level <= .88 and start <= 2.65 and end >= 3.25 and arc >= .12:
        return "挑球候选", "前区低位触球，球路上拱后抵达对手较深位置"
    if level >= 1.10 and end <= 2.45 and arc >= .045 and elapsed >= .58:
        return "吊球候选", "头上触球，对手下一次触球显著靠前"
    if start <= 2.45 and end <= 2.45 and level <= 1.09 and arc < .075 and elapsed <= .85:
        return "网前球候选", "双方近网触球，飞行较短"
    if level >= 1.20 and next_level is not None and next_level <= .84 and arc < .055 and elapsed <= .66:
        return "杀球候选", "头上出手后短时间压到对手低位"
    if .65 <= level <= 1.09 and next_level is not None and .54 <= next_level <= 1.11 and arc < .046 and elapsed <= .66:
        return "平抽候选", "两侧触球高度接近且画面球路偏平"
    if arc >= .12 and elapsed >= .82:
        return "高弧线过渡", posture + "，球可见上拱，具体挥拍和球种仍有歧义"
    if elapsed <= .85:
        return "短节奏回球", posture + "，对方在 0.85 秒内出现下一次候选触球"
    return posture, "姿态可辨，飞行证据不足以区分细球种"


def shot_tactics(data, hits, rally):
    samples, ball = data["samples"], data.get("ball", [])
    times, ball_times = [row[0] for row in samples], [row[0] for row in ball]
    levels = [contact_height(h, nearest_player(samples, times, h["player"], h["t"], pose=True)) for h in hits]
    descriptions, exchanges = [], []
    for i, hit in enumerate(hits):
        reply = hits[i+1] if i+1 < len(hits) else None
        flight = flight_evidence(ball, ball_times, hit, reply, data["fps"], data["dimensions"][1]) if reply else None
        label, basis = classify(hit, reply, levels[i], levels[i+1] if reply else None, flight)
        descriptions.append({"action": label, "action_basis": basis})
        if not flight or not rally:
            continue
        side, opp = hit["player"], reply["player"]
        start = nearest_player(samples, times, opp, hit["t"])
        recovery = nearest_player(samples, times, side, reply["t"])
        movement = dist(start[:2], reply["foot"]) if start else None
        amount = None
        if recovery and abs(hit["foot"][0]-3.05) >= .9:
            amount = abs(hit["foot"][0]-3.05)-abs(recovery[0]-3.05)
        exchanges.append({"t":hit["t"],"reply":reply["t"],"side":side,"action":label,
                          "depth":round(depth(reply["foot"], opp),2),
                          "x":round(reply["foot"][0] if opp==0 else 6.1-reply["foot"][0],2),
                          "time":round(flight[0],2),
                          "move":round(movement,2) if movement is not None else None,
                          "recover":round(amount,2) if amount is not None else None})
    return descriptions, exchanges


def coaching(report):
    players = []
    for side in range(2):
        shots = [s for row in report for s in row["shots"] if s["side"] == side]
        replies = [e for row in report for e in row["exchanges"] if e["side"] == side]
        counters = [e for row in report for e in row["exchanges"] if e["side"] != side and e["move"] is not None]
        arc = [e for e in replies if e["action"] in ("高远球候选", "挑球候选", "高弧线过渡")]
        depths = [e["depth"] for e in replies]
        changes = []
        for row in report:
            items = [e for e in row["exchanges"] if e["side"] == side]
            changes.extend((a,b) for a,b in zip(items, items[1:])
                           if .3 <= b["t"]-a["reply"] <= 2.4 and abs(b["depth"]-a["depth"]) >= 1.5)
        lateral = [e for e in replies if e["recover"] is not None]
        hard = max(counters, key=lambda e: e["move"]/e["time"], default=None)
        result = {"counts":dict(Counter(s["action"] for s in shots)), "replies":replies,
                  "examples":[], "source":COACH_SOURCE}
        if len(replies)<3:
            result.update(reading="有连贯球路并能接上对手下一拍的样本不足，暂难判断打法。",
                          exercise="先在同类机位收集更多完整回合，再比较长短组合与击球后的衔接。",
                          measure="每段保留发球到死球。选能同时看清两人和球路的录像。")
        elif changes:
            a,b=max(changes,key=lambda pair:abs(pair[0]["depth"]-pair[1]["depth"]))
            result.update(reading=f"看到 {len(changes)} 组同回合深浅变化。对手在两次接球间纵深差至少 1.5 米。最明显的一组里，对手触球位置距网从 {a['depth']:.1f} 米变到 {b['depth']:.1f} 米。可以继续利用这种纵深变化。",
                          exercise="练两拍深浅组合。先把第一拍送到后场；对手退得深时，第二拍用相似准备动作打直线吊球，再跟一步准备接网前回球。来球过身时改打深球，争取重建站位。",
                          measure="做 10 组。记录第二拍能否将对手带到更浅的触球区，以及自己能否在对方触球前后及时完成分腿起动。")
            result["examples"].append({"t":a["t"],"end":b["reply"],"label":"深浅变化"})
        else:
            deep=sum(d>=3.25 for d in depths)
            result.update(reading=f"{len(replies)} 次能接上对手下一拍的出球里，有 {len(arc)} 次是可见的高弧线球路，{deep} 次后对手在离网至少 3.25 米处接球。",
                          exercise="做后场高远球与吊球二选一训练。被压到身后时先打有高度和深度的直线球，争取恢复。能在身前取球、对手还在后场时，再试直线吊球并准备接下一拍。",
                          measure="做 10 组随机喂球。记录该打深时能否让对手后撤，该打短时能否让对手提前进入前场，以及击球后的第一步。")
            example=max(arc or replies,key=lambda e:e["depth"])
            result["examples"].append({"t":example["t"],"end":example["reply"],"label":"深球后的对手接球"})
        if hard and hard["move"]>=1.1 and hard["time"]<=1.35:
            result["receive"]=(f"一次较紧的接球，{hard['time']:.2f} 秒内从对手出球时的位置移到接球位置，"
                               f"直线位移约 {hard['move']:.1f} 米。")
            result["examples"].append({"t":hard["t"],"end":hard["reply"],"label":"短时间被调动"})
            if len(replies)>=3 and not changes and hard["move"]/hard["time"] >= 1.8:
                result["exercise"] = (
                    "保留把球打深的选择，优先练被提速后的第一步。陪练随机给一深一浅。观察对手触球时做小幅分腿起动，"
                    "先稳住向来球方向的第一步。若触球落在身后或明显偏低，先用直线深球争取恢复；能在身前早接时，再试软挡到网前。")
                result["measure"] = (
                    "做 10 组。记录对手触球时自己是否已进入可起动姿态，以及被迫低位接球后能否回出有深度的球。")

        if len(lateral)>=3:
            value=median(e["recover"] for e in lateral)
            result["recovery"]=f"{len(lateral)} 次侧向出手后，到对手下一次候选触球时，向中路回移的中位数约 {value:.1f} 米。"
        players.append(result)
    return players

