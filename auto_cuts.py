"""Detect persistent frame discontinuities, including edits between the same camera view."""
from collections import deque

import cv2
import numpy as np


def difference(a,b):
    delta=np.max(np.abs(a-b),axis=2)
    return float(delta.mean()),float(np.mean(delta>50))


def hard_cuts(cap, fps, count, progress):
    previous=None
    older=None
    history=deque(maxlen=max(5,min(60,round(fps*.7))))
    candidates=[]
    cuts=set()
    for index in range(count):
        ok,frame=cap.read()
        if not ok:
            break
        current=cv2.resize(frame,(320,180),interpolation=cv2.INTER_AREA).astype(np.int16)
        if previous is not None:
            delta,area=difference(previous,current)
            if delta>=2.8 and area>=.006 and history:
                typical,normal_area=np.median(history,axis=0)
                if delta>=max(2.8,3.8*typical) and area>=max(.006,2.3*normal_area):
                    # The falling edge of a single-frame flash returns to the earlier view.
                    if older is None or difference(older,current)[0]>=.58*delta:
                        candidates.append((index,previous,current,delta,area))
            history.append((delta,area))
        # A one-frame exposure flash usually reverts; an edit persists.
        for when,before,after,delta,area in candidates[:]:
            if index<when+2:
                continue
            sustained,sustained_area=difference(before,current)
            next_change,_=difference(after,current)
            if sustained>=.65*delta and sustained_area>=.6*area and next_change<=.64*sustained:
                cuts.add(when)
            candidates.pop(0)
        if index%max(1,round(fps*2))==0:
            progress({"phase":"检测剪辑接缝","fraction":.045*index/count})
        older,previous=previous,current
    cap.set(cv2.CAP_PROP_POS_FRAMES,0)
    return cuts

