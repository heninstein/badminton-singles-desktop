"""Complement short-range wrist detections with downward-to-outgoing flight changes."""
from bisect import bisect_left, bisect_right
from math import dist

import numpy as np


def flight_contacts(data):
    ball,samples=data["ball"],data["samples"]
    width=data["dimensions"][0]
    times=[row[0] for row in ball]
    sample_times=[row[0] for row in samples]
    # Scale reach to the player's apparent height. Median heights also cover
    # frames where the detector found feet but the pose head was occluded.
    heights=[[],[]]
    for _,players in samples:
        for side,p in enumerate(players):
            if p and not p[5] and p[6] and p[6][0]:
                heights[side].append(p[3]-p[6][0][1])
    typical_height=[float(np.median(h)) if h else 0. for h in heights]
    candidates=[]
    for i,p in enumerate(ball):
        t,x,y,confidence=p
        left=bisect_right(times,t-.075)-1
        right=bisect_left(times,t+.075)
        if left<0 or right>=len(ball):
            continue
        a,b=ball[left],ball[right]
        dt1,dt2=t-a[0],b[0]-t
        if max(dt1,dt2)>.201:
            continue
        v1=(np.array([x,y])-a[1:3])/dt1
        v2=(np.array(b[1:3])-[x,y])/dt2
        speed1,speed2=np.linalg.norm(v1),np.linalg.norm(v2)
        if v1[1]<width*.065 or min(speed1,speed2)<width*.12:
            continue
        cosine=np.dot(v1,v2)/(speed1*speed2)
        if cosine>.50 or v2[1]>v1[1]-width*.11:
            continue
        choices={}
        for ts,players in samples[bisect_left(sample_times,t-.30):bisect_right(sample_times,t+.30)]:
            for side,person in enumerate(players):
                if not person or person[5] or not heights[side]:
                    continue
                px,py=person[2:4]
                joints=person[6]
                height=(py-joints[0][1] if joints and joints[0] else typical_height[side])
                if height<width*.034 or not .30<(py-y)/height<2.05:
                    continue
                wrists=[j for j in joints[5:7] if j] if joints else []
                # Overhead returns can be above the head by an arm plus racket.
                torso=dist((x,y),(px,py-1.18*height))/height
                wrist=min((dist((x,y),j)/height for j in wrists),default=3)
                cost=min(torso+.17,wrist)+abs(t-ts)*1.5
                if cost<.96 and (side not in choices or cost<choices[side][0]):
                    choices[side]=(cost,person[:2],"flight_reach")
        for side in range(2):
            if side in choices or not heights[side]:
                continue
            # A short, bracketed occlusion can be bridged. Require detections
            # on both sides and restrict player displacement through the gap.
            index=bisect_left(sample_times,t)
            before=next(((ts,ps[side]) for ts,ps in reversed(samples[max(0,index-8):index])
                         if ps[side] and not ps[side][5]),None)
            after=next(((ts,ps[side]) for ts,ps in samples[index:index+8]
                        if ps[side] and not ps[side][5]),None)
            if not before or not after:
                continue
            ta,pa=before
            tb,pb=after
            if min(t-ta,tb-t)<.18 or max(t-ta,tb-t)>.58 or tb-ta>.99 or dist(pa[:2],pb[:2])>1.9:
                continue
            point=np.array(pa[:4])+(np.array(pb[:4])-pa[:4])*(t-ta)/(tb-ta)
            estimates=[p[3]-p[6][0][1] for p in (pa,pb) if p[6] and p[6][0]]
            height=float(np.median([*estimates,typical_height[side]]))
            if height<=0:
                continue
            dx,dy=abs(x-point[2])/height,(point[3]-y)/height
            if dx<.65 and .55<dy<2.28 and cosine<.27:
                choices[side]=(.35+dx*.45+abs(dy-1.35)*.31,point[:2].round(3).tolist(),"flight_interpolated")
        ranked=sorted((cost,side,foot,source) for side,(cost,foot,source) in choices.items())
        if not ranked or len(ranked)>1 and ranked[1][0]-ranked[0][0]<.16:
            continue
        cost,side,foot,source=ranked[0]
        merit=round(float(confidence*(1-cosine)/(1+cost)),3)
        candidates.append(dict(t=t,pixel=[x,y],foot=foot,player=side,evidence=source,strength=merit))
    hits=list(data["hits"])
    for candidate in sorted(candidates,key=lambda h:-h["strength"]):
        if all(abs(candidate["t"]-h["t"])>=.36 for h in hits):
            hits.append(candidate)
    hits.sort(key=lambda h:h["t"])
    for i,hit in enumerate(hits):
        hit.pop("cross_kmh",None)
        if i:
            prev=hits[i-1]
            elapsed=hit["t"]-prev["t"]
            if prev["player"]!=hit["player"] and .22<=elapsed<=2.7:
                hit["cross_kmh"]=round(dist(hit["foot"],prev["foot"])/elapsed*3.6,1)
    return hits
