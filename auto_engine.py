"""Automatic fixed rear-view singles court and rally-candidate detection."""
import math
from itertools import combinations, product

import cv2
import numpy as np

from analysis_core import analyze
from auto_contacts import flight_contacts
from auto_cuts import hard_cuts

# BWF court lines, in metres. The net is deliberately excluded.
OUTLINE = np.float32([[0, 0], [6.1, 0], [6.1, 13.4], [0, 13.4]])
LINES = ([((0, y), (6.1, y)) for y in (0, .76, 4.72, 8.68, 12.64, 13.4)] +
         [((x, 0), (x, 13.4)) for x in (0, .46, 5.64, 6.1)] +
         [((3.05, 0), (3.05, 4.72)), ((3.05, 8.68), (3.05, 13.4))])
TEMPLATE = np.float32([np.linspace(a, b, 35)[1:-1] for a, b in LINES])


INTERIOR = np.float32([[[x,y] for x in np.linspace(.70,5.4,16)]
                       for y in np.linspace(1.1,12.25,16)])

def court_features(frame, *, off_axis=False):
    height, width = frame.shape[:2]
    scale = min(1, 720 / width, 600 / height)
    frame = cv2.resize(frame, (round(width*scale), round(height*scale)))
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    # Local brightness peaks retain painted lines, even on grey or wooden courts.
    ridge = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, np.ones((11, 11), np.uint8))
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    ridge_min, gray_min, saturation_max = (8, 55, 165) if off_axis else (15, 87, 135)
    mask = np.uint8((ridge >= ridge_min) & (gray >= gray_min) & (hsv[:, :, 1] <= saturation_max))*255
    dist = cv2.distanceTransform(255-mask, cv2.DIST_L2, 3)
    return mask, np.exp(-.5*(np.minimum(dist,12)/1.65)**2)


def template_score(corners, support):
    matrix = cv2.getPerspectiveTransform(OUTLINE, np.float32(corners))
    pts = np.rint(cv2.perspectiveTransform(TEMPLATE, matrix)).astype(np.int32)
    scores = support[pts[:, :, 1].clip(0, support.shape[0]-1),
                     pts[:, :, 0].clip(0, support.shape[1]-1)].mean(axis=1)
    # Internal geometry must match as well as the four outside edges.
    score=float(.68*scores.mean()+.32*np.sort(scores)[2:6].mean())
    if score<.70:
        return score
    # Spectator stands, advertising and waving flags can contain dense white edges.
    # Painted markings must stand out from the interior floor texture.
    floor=np.rint(cv2.perspectiveTransform(INTERIOR,matrix)).astype(np.int32)
    background=support[floor[:,:,1].clip(0,support.shape[0]-1),floor[:,:,0].clip(0,support.shape[1]-1)].mean()
    return score if score-background>=.23 else 0.


def line_families(mask, cropped=False, *, off_axis=False):
    h, w = mask.shape
    if off_axis:
        mask = mask.copy()
        mask[:round(.52*h)] = 0
    segments = cv2.HoughLinesP(mask, 1, np.pi/720 if cropped else np.pi/360,
                              max(14, w//32 if off_axis else w//26),
                              minLineLength=max(15, w//21 if off_axis else w//16),
                              maxLineGap=max(4, w//55))
    buckets = [[], [], []]
    if segments is None:
        return buckets
    for x, y, x1, y1 in segments[:, 0].astype(float):
        dx, dy = x1-x, y1-y
        if max(y,y1)<.14*h:
            continue
        if abs(dy) <= (.20 if off_axis else .15)*abs(dx):
            m = dy/dx
            family = 0
            b = y-m*x
            intercept = m*w*.5+b
        elif dy and abs(dx/dy) < (5.2 if off_axis else 3.8 if cropped else 2.1):
            m = dx/dy
            b = x-m*y
            intercept = m*h*.75+b
            family = 1 if off_axis or intercept<w*.5 else 2
            if not off_axis and ((family==1 and m>.30) or (family==2 and m<-.30)):
                continue
        else:
            continue
        buckets[family].append((math.hypot(dx,dy),m,b,intercept))
    distinct = []
    for index,bucket in enumerate(buckets):
        kept = []
        for _,m,b,pos in sorted(bucket,reverse=True):
            if all(abs(pos-p)>max(2.8,w*.006) or abs(m-s)>.065 for s,_,p in kept):
                kept.append((m,b,pos))
            if len(kept) >= (24 if cropped else 18 if index==0 else 10):
                break
        distinct.append(kept)
    return distinct


def crossing(horizontal, side):
    a,b,_ = horizontal
    c,d,_ = side
    x = (c*b+d)/(1-a*c)
    return (x,a*x+b)


def locate(mask,support):
    h,w = mask.shape
    rows,left,right = line_families(mask)
    best, selected = .76,None
    for upper,lower in combinations(sorted(rows,key=lambda r:r[2]),2):
        if lower[2]-upper[2]<.20*h or lower[2]<.48*h:
            continue
        for l in left:
            tl,bl = crossing(upper,l),crossing(lower,l)
            if min(tl[0],bl[0])<0:
                continue
            for r in right:
                tr,br = crossing(upper,r),crossing(lower,r)
                top,bottom = tr[0]-tl[0],br[0]-bl[0]
                if not (.16*w<top and .29*w<bottom and .20<top/bottom<1.09):
                    continue
                corners = np.float32([tl,tr,br,bl])
                if corners[:,0].max()>w-1 or corners[:,1].min()<0 or corners[:,1].max()>h-1:
                    continue
                score = template_score(corners,support)
                if score>best:
                    best,selected=score,corners
    return (None,0.) if selected is None else (selected/[w-1,h-1],best)



SHORTS = np.float32([[0, 4.72], [6.1, 4.72], [6.1, 8.68], [0, 8.68]])


def visible_court_score(matrix, support, *, off_axis=False):
    h, w = support.shape
    points = cv2.perspectiveTransform(TEMPLATE, matrix)
    x, y = np.rint(points).astype(int).transpose(2, 0, 1)
    visible = (0 <= x) & (x < w) & (0 <= y) & (y < h)
    count = visible.sum(axis=1)
    scores = (support[y.clip(0, h-1), x.clip(0, w-1)] * visible).sum(axis=1) / count.clip(1)
    # Both short lines, the four sidelines and an independent service box feature
    # guard against plausible-looking fits to adjacent courts or net edges.
    if (min(count[[2, 3, 6, 7, 8, 9]]) < 14 or min(scores[2:4]) < .64
            or min(scores[6:10]) < .52):
        return 0.
    if off_axis:
        if min(scores[10:12]) < .58 or max(scores[[0, 1, 4, 5]]) < .48:
            return 0.
    elif max(scores[:2]) < .63:
        return 0.
    floor = cv2.perspectiveTransform(INTERIOR, matrix)
    fx, fy = np.rint(floor).astype(int).transpose(2, 0, 1)
    inside = (0 <= fx) & (fx < w) & (0 <= fy) & (fy < h)
    background = support[fy[inside], fx[inside]].mean() if inside.any() else 1.
    if off_axis:
        merit = (.58*scores[[2, 3, 6, 7, 8, 9]].mean() + .22*scores[10:12].mean()
                 + .20*max(scores[[0, 1, 4, 5]]))
    else:
        merit = .55*scores[[2, 3, 6, 7, 8, 9]].mean() + .35*scores[:2].mean() + .10*max(scores[10:])
    return float(merit) if merit-background >= .31 else 0.


def locate_cropped(frame, *, off_axis=False):
    mask, support = court_features(frame, off_axis=off_axis)
    h, w = mask.shape
    rows, left, right = line_families(mask, cropped=True, off_axis=off_axis)
    # A sideline's angle and position relative to the screen center depend on camera placement.
    sides = list(combinations(left, 2) if off_axis else product(left, right))
    candidates = []
    for upper, lower in combinations(sorted(rows, key=lambda row: row[2]), 2):
        if not (.038*h <= lower[2]-upper[2] <= .30*h and lower[2] >= .48*h):
            continue
        for l, r in sides:
            tl, bl = crossing(upper, l), crossing(lower, l)
            tr, br = crossing(upper, r), crossing(lower, r)
            if off_axis and tl[0] > tr[0]:
                tl, tr, bl, br = tr, tl, br, bl
            top, bottom = tr[0]-tl[0], br[0]-bl[0]
            if not (.16*w < top < bottom < .95*w and .48 < top/bottom < .88):
                continue
            corners = np.float32([tl, tr, br, bl])
            if np.any(corners < 0) or np.any(corners > [w-1, h-1]):
                continue
            matrix = cv2.getPerspectiveTransform(SHORTS, corners)
            if min(OUTLINE @ matrix[2, :2] + matrix[2, 2]) <= 0:
                continue
            outline = cv2.perspectiveTransform(OUTLINE[None], matrix)[0]
            if not (0 <= outline[0, 1] < h and 0 <= outline[1, 1] < h
                    and h < max(outline[2:, 1]) < 1.8*h
                    and 0 < outline[2, 0]-outline[3, 0] < 2.4*w):
                continue
            score = visible_court_score(matrix, support, off_axis=off_axis)
            if score >= .73:
                candidates.append((score, corners))
    if not candidates:
        return None
    score, corners = max(candidates, key=lambda pair: pair[0])
    if any(other_score >= score-.035 and np.max(abs(other-corners)) > .018*w
           for other_score, other in candidates):
        return None
    return (corners/[w-1, h-1]).tolist(), round(score, 3)


def representative_frames(cap, low, high, fps):
    frames = []
    for fraction in (.10, .23, .36, .50, .64, .77, .90):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int((low + fraction*(high-low))*fps))
        ok, frame = cap.read()
        if ok:
            height, width = frame.shape[:2]
            scale = min(1, 720/width, 600/height)
            frames.append(cv2.resize(frame, (round(width*scale), round(height*scale))))
    return frames


def cropped_fit_score(corners, frames, *, off_axis=False):
    scores = []
    for frame in frames:
        _, support = court_features(frame, off_axis=off_axis)
        h, w = support.shape
        matrix = cv2.getPerspectiveTransform(SHORTS, np.float32(corners * np.array([w-1, h-1])))
        scores.append(visible_court_score(matrix, support, off_axis=off_axis))
    return float(np.median(scores))


def fit_cropped_pieces(cap, pieces, fps, *, off_axis=False):
    for piece in pieces:
        if piece["corners"] is not None:
            continue
        frames = representative_frames(cap, piece["start"], piece["end"], fps)
        if len(frames) < 5:
            continue
        fit = locate_cropped(np.uint8(np.median(frames, axis=0)), off_axis=off_axis)
        score = cropped_fit_score(fit[0], frames, off_axis=off_axis) if fit else 0.
        if score >= .68:
            piece.update(corners=fit[0], line_support=round(score, 3),
                         calibration_kind="shorts", off_axis=off_axis)

    # Close fits across edits may be reused only after verification on the new frames.
    strongest = max((p for p in pieces if p.get("off_axis")) if off_axis else (),
                    key=lambda p: p["line_support"], default=None)
    for index, piece in enumerate(pieces):
        stable_fit = piece["corners"] is not None
        if stable_fit:
            if not (off_axis and piece.get("off_axis") and strongest is not piece
                    and np.max(abs(np.subtract(strongest["corners"], piece["corners"]))) <= .04):
                continue
            neighbors = [strongest]
        else:
            neighbors = [p for p in pieces[max(0, index-1):index+2]
                         if p["corners"] is not None and p.get("off_axis") == off_axis]
        if not neighbors:
            continue
        frames = representative_frames(cap, piece["start"], piece["end"], fps)
        if len(frames) < 5:
            continue
        verified = [(cropped_fit_score(p["corners"], frames, off_axis=off_axis), p) for p in neighbors]
        score, neighbor = max(verified, key=lambda pair: pair[0])
        if score >= .72 and (not stable_fit or score >= piece["line_support"]-.02):
            piece.update(corners=neighbor["corners"], line_support=round(score, 3),
                         calibration_kind="shorts", off_axis=off_axis)


def cropped_intervals(cap, interval, cuts, fps):
    # Fit to median images without pooling footage across edits.
    start, end = interval["start"], interval["end"]
    boundaries = [start, *(cut/fps for cut in sorted(cuts) if start < cut/fps < end), end]
    pieces = [dict(interval, start=low, end=high) for low, high in zip(boundaries, boundaries[1:])]
    fit_cropped_pieces(cap, pieces, fps)
    if any(piece["corners"] is None for piece in pieces):
        fit_cropped_pieces(cap, pieces, fps, off_axis=True)
    return pieces


def camera_intervals(path, progress, *, detected_cuts=None):
    cap = cv2.VideoCapture(str(path))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not cap.isOpened() or not math.isfinite(fps) or fps <= 0 or count < 1:
            raise ValueError("无法读取录像时长或帧率。")
        duration = count/fps
        cuts=hard_cuts(cap,fps,count,progress)
        if detected_cuts is not None:
            detected_cuts.update(cuts)
        intervals=[]
        corners=None

        last_search=-math.inf
        step=max(1,round(fps*.5))
        last_decoded=-1
        for index in range(count):
            if not cap.grab():
                break
            if index%step and index not in cuts:
                continue
            ok,frame=cap.retrieve()
            if not ok:
                continue
            last_decoded=index
            t=index/fps
            cut=index in cuts
            mask,support=court_features(frame)
            h,w=mask.shape
            score=template_score(corners*[w-1,h-1],support) if corners is not None else 0
            if cut or score<.71:
                old=corners
                corners=None
                if old is not None or cut or t-last_search>=1.48:
                    corners,score=locate(mask,support)
                    last_search=t
                changed=(old is None)!=(corners is None) or (cut and corners is not None)
                if old is not None and corners is not None:
                    changed |= np.max(abs(np.asarray(intervals[-1]["corners"])-corners))>.012
            else:
                changed=False
            if not intervals or changed:
                if intervals:
                    intervals[-1]["end"]=t
                intervals.append({"start":t,"end":duration,"corners":None if corners is None else corners.tolist(),
                                  "line_support":round(score,3)})
            progress({"phase":"自动识别全场镜头与场线","fraction":.045+.075*index/count})
        if last_decoded<0:
            raise ValueError("录像没有可解码画面。")
        if intervals[0]["start"]>0:
            intervals.insert(0,{"start":0.,"end":intervals[0]["start"],"corners":None})
        decoded_end=min(duration,(last_decoded+step)/fps)
        if decoded_end<duration:
            intervals[-1]["end"]=decoded_end
            intervals.append({"start":decoded_end,"end":duration,"corners":None})
        resolved = []
        for interval in intervals:
            if interval["corners"] is None and interval["end"]-interval["start"] >= .55:
                resolved.extend(cropped_intervals(cap, interval, cuts, fps))
            else:
                resolved.append(interval)
        return duration, fps, resolved
    finally:
        cap.release()


def rally_groups(hits):
    groups=[]
    for h in sorted(hits,key=lambda p:p["t"]):
        if not groups or h["t"]-groups[-1][-1]["t"]>3.0:
            groups.append([])
        groups[-1].append(h)
    return [g for g in groups if any(a["player"]!=b["player"] and .22<=b["t"]-a["t"]<=2.7
                                      for a,b in zip(g,g[1:]))]


def partition(result,start,end,line_support):
    groups=rally_groups(result["hits"])
    # A camera window with insufficient alternating evidence stays explicitly unclassified.
    spans=[]
    cursor=start
    for group in groups:
        low=max(cursor,group[0]["t"]-.65)
        high=min(end,group[-1]["t"]+.65)
        if low>cursor:
            spans.append((cursor,low,"court_window"))
        spans.append((low,high,"rally_candidate"))
        cursor=high
    if cursor<end:
        spans.append((cursor,end,"court_window"))
    output=[]
    for low,high,kind in spans:
        def inside(t):
            return low<=t<high or (high==end and t==high)
        samples=[s for s in result["samples"] if inside(s[0])]
        if not samples:
            continue
        data=dict(result,samples=samples,ball=[p for p in result["ball"] if inside(p[0])],
                  hits=[dict(h) for h in result["hits"] if inside(h["t"])],
                  bounds=[samples[0][0],samples[-1][0]])
        if data["hits"]:
            data["hits"][0].pop("cross_kmh",None)
        output.append({"start":low,"end":high,"kind":kind,"line_support":line_support,"result":data})
    return output


def auto_analyze(path, progress=lambda info:None, *, profile="full", calibration=None):
    if calibration:
        cap = cv2.VideoCapture(str(path))
        try:
            fps = cap.get(cv2.CAP_PROP_FPS)
            count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if not cap.isOpened() or not math.isfinite(fps) or fps <= 0 or count < 1:
                raise ValueError("无法读取录像时长或帧率。")
            duration = count/fps
            cuts = sorted(hard_cuts(cap, fps, count, progress))
        finally:
            cap.release()
        edges = [0., *(index/fps for index in cuts), duration]
        intervals = [{"start":a, "end":b, "corners":calibration["corners"], "line_support":None, "calibration_kind":calibration["kind"]}
                     for a,b in zip(edges, edges[1:])]
    else:
        detected_cuts = set()
        duration,fps,intervals=camera_intervals(path,progress,detected_cuts=detected_cuts)
    output={"segments":[],"skipped":[],"duration":duration,"profile":profile,
            "calibration":"manual" if calibration else "auto"}
    if calibration:
        output["cuts"] = edges[1:-1]
    else:
        output["cuts"] = sorted(cut/fps for cut in detected_cuts)
        output["partial_court"] = any(i.get("calibration_kind") == "shorts" for i in intervals)
    detail = profile == "full"
    for interval in intervals:
        start,end=interval["start"],interval["end"]
        corners=interval["corners"]
        if corners is None or end-start<.55:
            output["skipped"].append({"start":start,"end":end,"reason":
                "场线不足，无法可靠自动标定" if corners is None else "镜头过短"})
            continue
        # Cut only model inference into bounded chunks. Rally grouping spans chunk seams.
        merged=None
        edges=np.linspace(start,end,math.ceil((end-start)/48)+1)
        for a,b in zip(edges,edges[1:]):
            last=max(a+(b-a)*.01,b-1/fps) if b<duration else b
            opts=dict(start=float(a),end=float(last),frequency=8 if detail else 6,
                      mode="singles",corners=corners,pose=detail,ball=detail,
                      calibration=interval.get("calibration_kind"))
            def update(info):
                progress(dict(info,fraction=.12+.88*(a+(b-a)*info["fraction"])/duration))
            piece=analyze(path,opts,update)
            if merged is None:
                merged=piece
            else:
                for name in ("samples","hits","ball"):
                    merged[name].extend(piece[name])
        merged["hits"]=flight_contacts(merged)
        segments=partition(merged,start,end,interval["line_support"])
        cursor=start
        for seg in segments:
            if seg["start"]>cursor:
                output["skipped"].append({"start":cursor,"end":seg["start"],"reason":"该区间没有轨迹采样帧"})
            cursor=seg["end"]
        if cursor<end:
            output["skipped"].append({"start":cursor,"end":end,"reason":"该区间没有轨迹采样帧"})
        output["segments"].extend(segments)
    progress({"phase":"自动分析完成","fraction":1.0})
    return output



