"""CPU badminton player tracking and calibrated ground-plane statistics."""
from functools import lru_cache
from itertools import permutations
import math
from pathlib import Path

import cv2
import numpy as np

from pose_overlay import estimate_pose
from shuttle import find_ball, hit_candidates
from vendor.court import create_calibration

WIDTH, LENGTH = 6.1, 13.4
CELL = 0.5
MAX_GAP = 0.55
MODEL = Path(__file__).resolve().parent / "models" / "yolox.onnx"


class PersonDetector:
    def __init__(self):
        cv2.setNumThreads(4)
        self.net = cv2.dnn.readNetFromONNX(str(MODEL.relative_to(Path.cwd())))
        self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
        grids, scales = [], []
        for stride in (8, 16, 32):
            x, y = np.meshgrid(np.arange(640 // stride), np.arange(640 // stride))
            grids.append(np.stack((x, y), axis=-1).reshape(-1, 2))
            scales.extend([stride] * x.size)
        self.grid = np.concatenate(grids)
        self.stride = np.asarray(scales)[:, None]

    def detect(self, frame, threshold):
        height, width = frame.shape[:2]
        scale = min(640 / width, 640 / height)
        size = (max(1, int(width * scale)), max(1, int(height * scale)))
        image = np.full((640, 640, 3), 114, dtype=np.float32)
        image[:size[1], :size[0]] = cv2.cvtColor(cv2.resize(frame, size), cv2.COLOR_BGR2RGB)
        self.net.setInput(np.ascontiguousarray(image.transpose(2, 0, 1)[None]))
        output = self.net.forward()[0]
        scores = output[:, 4] * output[:, 5]
        mask = scores >= threshold
        if not mask.any():
            return []
        center = (output[mask, :2] + self.grid[mask]) * self.stride[mask]
        size = np.exp(np.clip(output[mask, 2:4], -10, 10)) * self.stride[mask]
        boxes = np.column_stack((center - size / 2, size)) / scale
        scores = scores[mask]
        keep = np.asarray(cv2.dnn.NMSBoxes(boxes.tolist(), scores.tolist(), threshold, 0.46)).reshape(-1)
        result = []
        for index in keep:
            x, y, w, h = boxes[index]
            if h < height * 0.025 or w < width * 0.010:
                continue
            x0, y0 = np.maximum([x, y], 0).astype(int)
            x1, y1 = np.minimum([x + w, y + h], [width, height]).astype(int)
            crop = frame[y0 + (y1-y0)//5:y0 + (y1-y0)//2, x0 + (x1-x0)//5:x1 - (x1-x0)//5]
            if crop.size:
                hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
                style = cv2.calcHist([hsv], [0, 1, 2], None, [8, 4, 4], [0, 180, 0, 256, 0, 256]).reshape(-1)
                style /= max(style.sum(), 1)
            else:
                style = np.zeros(128, dtype=np.float32)
            result.append(([float(x + w / 2), float(y + h * 0.96)], float(scores[index]), style, (x, y, w, h)))
        return result


@lru_cache(maxsize=1)
def detector():
    return PersonDetector()


class Pair:
    def __init__(self, count):
        self.tracks = [None] * count

    def update(self, candidates, timestamp, frame=None):
        count = len(self.tracks)
        candidates = sorted(candidates, key=lambda value: value[2], reverse=True)[:5]
        if all(track is None for track in self.tracks):
            if len(candidates) < count:
                return [None] * count
            candidates = sorted(candidates[:count], key=lambda value: value[0][0])
            for index, (xy, _, _, appearance, _) in enumerate(candidates):
                self.tracks[index] = (xy, timestamp, appearance)
        candidates += [None] * count
        costs = []
        for track in self.tracks:
            last, previous, appearance = track
            dt = timestamp - previous
            row = []
            for candidate in candidates:
                if candidate is None:
                    row.append(1.45)
                    continue
                xy, _, confidence, style, _ = candidate
                distance = float(np.linalg.norm(xy - last))
                gate = min(4.0, 0.55 + 9 * dt)
                if distance > gate or (dt > 0.9 and float(np.minimum(style, appearance).sum()) < 0.15):
                    row.append(100)
                    continue
                difference = 1 - float(np.minimum(style, appearance).sum())
                row.append(distance / gate + difference * 0.75 + (1 - confidence) * 0.22)
            costs.append(row)
        ranked = sorted((sum(costs[index][choice] for index, choice in enumerate(order)), order)
                        for order in permutations(range(len(candidates)), count))
        best_cost, choice = ranked[0]
        alternatives = [cost for cost, order in ranked[1:] if any(
            order[i] != choice[i] and (candidates[order[i]] is not None or candidates[choice[i]] is not None)
            for i in range(count))]
        ambiguous = bool(alternatives and alternatives[0] - best_cost < 0.14)
        output = []
        for index, selection in enumerate(choice):
            picked = candidates[selection]
            if picked is None:
                output.append(None)
                continue
            xy, pixel, confidence, appearance, box = picked
            old_xy, old_time, previous_style = self.tracks[index]
            gap = timestamp - old_time
            # Smooth only adjacent samples and avoid crossing missing intervals.
            if 0 < gap <= MAX_GAP and not ambiguous:
                xy = old_xy * 0.28 + xy * 0.72
            if not ambiguous:
                self.tracks[index] = (xy, timestamp, previous_style * 0.84 + appearance * 0.16)
            output.append([round(float(xy[0]), 3), round(float(xy[1]), 3),
                           round(pixel[0], 1), round(pixel[1], 1), round(confidence, 3), ambiguous or gap > MAX_GAP,
                           estimate_pose(frame, box) if frame is not None and not ambiguous else None])
        return output


def far_court_crop(geometry, width, height):
    """Pixel bounds around the far half, with headroom for a standing player."""
    corners = geometry.court_to_image([[-.55, -.65], [WIDTH+.55, -.65],
                                      [WIDTH+.55, LENGTH/2], [-.55, LENGTH/2]])
    left = max(0, math.floor(corners[:, 0].min()) - round(width*.012))
    right = min(width, math.ceil(corners[:, 0].max()) + round(width*.012))
    top = max(0, math.floor(corners[:, 1].min()) - round(height*.17))
    bottom = min(height, math.ceil(corners[:, 1].max()) + round(height*.02))
    if right-left >= width*.80 or right-left < 48 or bottom-top < 48:
        return None
    return left, top, right, bottom


def detect_far_region(engine, frame, geometry, crop):
    left, top, right, bottom = crop
    candidates = []
    for pixel, score, appearance, box in engine.detect(frame[top:bottom, left:right], .34):
        x, y, width, height = box
        if x <= 2 or y <= 2 or x+width >= right-left-2 or y+height >= bottom-top-2:
            continue
        pixel = [pixel[0]+left, pixel[1]+top]
        try:
            position = geometry.image_to_court([pixel])[0]
        except ValueError:
            continue
        if -.55 <= position[0] <= WIDTH+.55 and -.65 <= position[1] < LENGTH/2:
            candidates.append((position, pixel, score, appearance, (x+left,y+top,width,height)))
    return candidates


def analyze(path, options, progress=lambda info: None):
    start = float(options["start"])
    end = float(options["end"])
    frequency = int(options["frequency"])
    count = 2 if options.get("mode") == "singles" else 4
    if not (math.isfinite(start) and math.isfinite(end) and 0 <= start < end <= start + 1800):
        raise ValueError("请检查起止时间。单次最多分析 30 分钟。")
    if frequency not in (4, 6, 8, 10):
        raise ValueError("请选择 4、6、8 或 10 Hz。")
    if end - start > 300 and frequency > 6:
        raise ValueError("超过 5 分钟的片段请选择 4 或 6 Hz。")
    use_pose = bool(options.get('pose', end - start <= 120)) and end - start <= 120
    use_ball = bool(options.get("ball", False))
    if use_ball and end-start > 60.01:
        raise ValueError("逐帧球轨迹最多分析 60 秒，请先选一个短回合。")
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise ValueError("无法解码视频。请尝试重新导出为 H.264 MP4。")
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not fps or frame_count < 1:
            raise ValueError("无法读取视频帧率或时长。")
        if end > frame_count / fps + 0.25:
            raise ValueError("分析终点超过视频时长。")
        try:
            corners = np.asarray(options["corners"], dtype=float)
            if corners.shape != (4, 2) or np.any(corners < 0) or np.any(corners > 1):
                raise ValueError("坐标范围出错")
            corners *= [width-1, height-1]
            mark = options.get("calibration")
            reference = {
                "near_short": [[0,0],[WIDTH,0],[WIDTH,8.68],[0,8.68]],
                "shorts": [[0,4.72],[WIDTH,4.72],[WIDTH,8.68],[0,8.68]],
            }.get(mark)
            geometry = create_calibration(corners, width, height, court_points=reference)
            outline = options["corners"] if reference is None else (
                geometry.court_to_image([[0,0],[WIDTH,0],[WIDTH,LENGTH],[0,LENGTH]]) / [width-1,height-1]
            ).tolist()
        except (ValueError, TypeError, KeyError) as error:
            raise ValueError("场地标定无效。请按远左、远右、近右、近左点击双打外角。") from error
        engine = detector()
        near, far = Pair(count // 2), Pair(count // 2)
        try:
            far_crop = far_court_crop(geometry, width, height) if count == 2 else None
        except ValueError:
            far_crop = None
        regional_checks = 0
        first = max(0, round(start * fps))
        last = min(frame_count - 1, round(end * fps))
        step = max(1, round(fps / frequency))
        cap.set(cv2.CAP_PROP_POS_FRAMES, first)
        samples = []
        for frame_number in range(first, last + 1):
            if not cap.grab():
                break
            if (frame_number - first) % step:
                continue
            ok, frame = cap.retrieve()
            if not ok:
                continue
            timestamp = frame_number / fps
            teams = [[], []]
            for pixel, score, appearance, box in engine.detect(frame, 0.23):
                try:
                    position = geometry.image_to_court([pixel])[0]
                except ValueError:
                    continue
                x, y = position
                if -0.75 <= x <= WIDTH + 0.75 and -0.9 <= y <= LENGTH + 0.9:
                    teams[int(y < LENGTH / 2)].append((position, pixel, score, appearance, box))
            if far_crop and not teams[1]:
                regional_checks += 1
                teams[1] = detect_far_region(engine, frame, geometry, far_crop)
            pose_frame = frame if use_pose else None
            positions = near.update(teams[0], timestamp, pose_frame) + far.update(teams[1], timestamp, pose_frame)
            samples.append([round(timestamp, 4), positions])
            if len(samples) == 1 or len(samples) % 8 == 0:
                progress({"fraction": (0.40 if use_ball else 1.0)*(frame_number-first) / max(1, last-first),
                          "samples": len(samples), "phase":"球员与骨架"})
        if not samples:
            raise ValueError("片段内没有可解码帧。")
        ball, hits = [], []
        if use_ball:
            cap.release()
            progress({"fraction":0.40,"phase":"羽毛球轨迹"})
            ball = find_ball(path,samples[0][0],samples[-1][0],width,height,fps,outline,
                             lambda done: progress({"fraction":0.40+0.60*done,"phase":"羽毛球轨迹"}))
            hits = hit_candidates(ball,samples,fps,width)
        return {"ball":ball,"hits":hits,"ball_enabled":use_ball,"samples": samples, "dimensions": [width, height], "courts": [WIDTH, LENGTH],
                "frequency": round(fps/step, 3), "fps": fps, "demo": False, "pose": use_pose,
                "bounds": [samples[0][0], samples[-1][0]], "corners": outline,
                "mode": "singles" if count == 2 else "doubles", "regional_checks": regional_checks}
    finally:
        cap.release()

