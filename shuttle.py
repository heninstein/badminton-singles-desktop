"""TrackNetV3 2D shuttle tracking, with conservative hit candidates."""
from bisect import bisect_left
from functools import lru_cache
import math

import cv2
import numpy as np

MODEL_SIZE = (512, 288)
BATCH = 8


@lru_cache(maxsize=1)
def model():
    return cv2.dnn.readNetFromONNX("models/tracknet3.onnx")


def resized(frame):
    return cv2.cvtColor(cv2.resize(frame, MODEL_SIZE, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)


def find_ball(video, low, high, width, height, fps, corners, report):
    cap = cv2.VideoCapture(str(video))
    first, last = round(low*fps), round(high*fps)
    try:
        if not cap.isOpened() or last-first < 4:
            return []
        reference = []
        for index in np.unique(np.linspace(first, last, 20).astype(int)):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
            ok, frame = cap.read()
            if ok:
                reference.append(resized(frame))
        if not reference:
            return []
        background = np.median(reference, axis=0).astype(np.float32)
        input_tensor = np.zeros((1, 32, MODEL_SIZE[1], MODEL_SIZE[0]), np.float32)
        input_tensor[0,:3] = background.transpose(2,0,1)/255
        x_min = max(0,min(p[0] for p in corners)-0.16)
        x_max = min(1,max(p[0] for p in corners)+0.16)
        y_min = max(0,min(p[1] for p in corners)-0.34)
        y_max = min(1,max(p[1] for p in corners)+0.10)
        left, right = int(x_min*MODEL_SIZE[0]), max(1,round(x_max*MODEL_SIZE[0]))
        top, bottom = int(y_min*MODEL_SIZE[1]), max(1,round(y_max*MODEL_SIZE[1]))
        result = []
        cv2.setNumThreads(4)
        engine = model()
        cap.set(cv2.CAP_PROP_POS_FRAMES, first)
        for batch in range(first, last+1,BATCH):
            obtained = 0
            for slot in range(BATCH):
                ok, frame = cap.read() if batch+slot<=last else (False,None)
                if not ok:
                    break
                rgb = resized(frame)
                obtained += 1
                input_tensor[0,3+slot*3:6+slot*3] = rgb.transpose(2,0,1)/255
            if not obtained:
                break
            for slot in range(obtained,BATCH):
                input_tensor[0,3+slot*3:6+slot*3]=input_tensor[0,3+(obtained-1)*3:6+(obtained-1)*3]
            engine.setInput(input_tensor)
            heatmaps = engine.forward()[0]
            for offset in range(obtained):
                heatmap=heatmaps[offset,top:bottom,left:right]
                flat=int(heatmap.argmax())
                y,x=divmod(flat,heatmap.shape[1])
                score=float(heatmap[y,x])
                time=round((batch+offset)/fps,4)
                if math.isfinite(score) and score>=0.55:
                    result.append([time,round((x+left)*width/MODEL_SIZE[0],1),
                                   round((y+top)*height/MODEL_SIZE[1],1),round(score,3)])
            report((batch-first+obtained)/max(1,last-first+1))
        return filter_track(result,fps,width)
    finally:
        cap.release()


def filter_track(points,fps,width):
    """Suppress isolated detections while retaining plausible adjacent positions."""
    def adjacent(a,b):
        dt = abs(a[0]-b[0])
        return 0 < dt <= 2.05/fps and math.dist(a[1:3],b[1:3]) <= width*3.7*dt
    return [p for i,p in enumerate(points) if
            (i>0 and adjacent(points[i-1],p)) or (i+1<len(points) and adjacent(points[i+1],p))]


def hit_candidates(ball,samples,fps,width):
    if len(ball)<5 or not samples:
        return []
    times=[s[0] for s in samples]
    hits=[]
    for i in range(2,len(ball)-2):
        center=ball[i]
        ta,tc,tb=ball[i-2][0],center[0],ball[i+2][0]
        if max(tc-ta,tb-tc)>3.05/fps:
            continue
        incoming=(np.array(center[1:3])-ball[i-2][1:3])/(tc-ta)
        outgoing=(np.array(ball[i+2][1:3])-center[1:3])/(tb-tc)
        lengths=np.linalg.norm([incoming,outgoing],axis=1)
        if min(lengths)<width*0.12:
            continue
        cosine=float(np.dot(incoming,outgoing)/np.prod(lengths))
        if cosine>0.14:
            continue
        choices=[]
        left=bisect_left(times,tc-0.18)
        right=bisect_left(times,tc+0.18)
        for t,players in samples[left:right]:
            for player,point in enumerate(players):
                if point is None or point[5]:
                    continue
                joints=point[6] if len(point)>6 else None
                head=joints[0] if joints else None
                height=abs(point[3]-head[1]) if head else width*0.065
                wrists=[joint for joint in joints[5:7] if joint] if joints else []
                fit=min((math.dist(center[1:3],wrist) for wrist in wrists),default=math.inf)
                time_penalty=abs(tc-t)*width*0.23
                if fit<=max(width*0.047,height*0.85):
                    choices.append((fit+time_penalty,player,point[:2],"wrist"))
                elif cosine<0.05:
                    upper=(point[2],point[3]-height*0.90)
                    fit=math.dist(center[1:3],upper)
                    if fit <= max(width*0.030,height*0.55):
                        choices.append((fit+time_penalty+width*0.025,player,point[:2],"player"))
        if not choices:
            continue
        fit,player,foot,evidence=min(choices)
        merit=(1-cosine)/(1+fit/(width*0.03))*center[3]
        candidate={"t":tc,"player":player,"pixel":center[1:3],"foot":foot,"evidence":evidence,"strength":round(float(merit),3)}
        if hits and tc-hits[-1]["t"]<0.34:
            if merit>hits[-1]["strength"]:
                hits[-1]=candidate
        else:
            hits.append(candidate)
    for previous,hit in zip(hits,hits[1:]):
        split=len(samples[0][1])//2
        flight=hit["t"]-previous["t"]
        if previous["player"]//split != hit["player"]//split and 0.22<=flight<=2.7:
            hit["cross_kmh"]=round(math.dist(previous["foot"],hit["foot"])/flight*3.6,1)
    return hits

