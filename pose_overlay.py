"""Pose keypoints from the verified OpenCV Zoo MediaPipe landmark model."""
from functools import lru_cache

import cv2
import numpy as np

JOINTS = (0, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32)
EDGES = ((1, 2), (1, 3), (3, 5), (2, 4), (4, 6),
         (1, 7), (2, 8), (7, 8), (7, 9), (8, 10),
         (9, 11), (10, 12), (11, 13), (12, 14), (11, 15), (12, 16))


@lru_cache(maxsize=1)
def pose_net():
    return cv2.dnn.readNetFromONNX("models/pose.onnx")


def estimate_pose(frame, box):
    x, y, width, height = box
    side = max(width, height) * 1.30
    left, top = x + width / 2 - side / 2, y + height / 2 - side / 2
    factor = 256 / side
    region = cv2.warpAffine(frame, np.array([[factor, 0, -left * factor], [0, factor, -top * factor]]),
                            (256, 256), flags=cv2.INTER_LINEAR)
    rgb = cv2.cvtColor(region, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    net = pose_net()
    net.setInput(rgb[None])
    outputs = {out.size: out for out in net.forward(net.getUnconnectedOutLayersNames())}
    if float(outputs[1].item()) < 0.56:
        return None
    landmarks = outputs[195].reshape(39, 5)[list(JOINTS)]
    points = []
    for px, py, _, visibility, presence in landmarks:
        # Sigmoid(logit) > .55 iff logit > .20.
        if min(float(visibility), float(presence)) < 0.20 or not (0 <= px < 256 and 0 <= py < 256):
            points.append(None)
        else:
            points.append([round(float(left + px / factor), 1), round(float(top + py / factor), 1)])
    return points if sum(point is not None for point in points) >= 6 else None

