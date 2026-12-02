
"""Download the exact ONNX files used in the desktop acceptance run."""
import argparse
import hashlib
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import sleep
from urllib.error import HTTPError, URLError
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent
ZOO = "https://media.githubusercontent.com/media/opencv/opencv_zoo/48b10fa505aeb51fbd127fc60a5c660040e823b7/models/"
TRACK = "https://huggingface.co/jinergenkai/badminton-analysis-web/resolve/a291e883f3d384f1f6ed4a63c683d9ea25a519b4/"
MODELS = {
    "yolox.onnx": (ZOO + "object_detection_yolox/object_detection_yolox_2022nov.onnx",
                   35858002, "c5c2d13e59ae883e6af3b45daea64af4833a4951c92d116ec270d9ddbe998063"),
    "pose.onnx": (ZOO + "pose_estimation_mediapipe/pose_estimation_mediapipe_2023mar.onnx",
                  5557238, "9d89c599319a18fb7d2e28451a883476164543182bafca5f09eb2cf767ed2f3f"),
    "tracknet3.onnx": (TRACK + "tracknet3_fp32.onnx?download=true",
                       45370661, "c0a4248e4626cb14c90375d8304d710caff0ef039590db9e3f515908fb19c513"),
}


def missing_models(profile):
    names = ("yolox.onnx",) if profile == "positions" else tuple(MODELS)
    result = []
    for name in names:
        path = ROOT / "models" / name
        if not path.is_file() or path.stat().st_size != MODELS[name][1]:
            result.append(name)
    return result


def fetch_model(name):
    url, size, expected = MODELS[name]
    target = ROOT / "models" / name
    if target.exists():
        with target.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"{target.name} SHA-256 不符。请把该文件移出 models 后重试。")
        print(f"Verified {name}")
        return
    tmp = None
    try:
        with (urlopen(url, timeout=45) as response,
              NamedTemporaryFile(dir=target.parent, suffix=".part", delete=False) as stream):
            tmp = Path(stream.name)
            digest = hashlib.sha256()
            length = 0
            while chunk := response.read(1024*1024):
                length += len(chunk)
                if length > size:
                    raise ValueError(f"{name}: 下载大小超过清单")
                stream.write(chunk)
                digest.update(chunk)
            if length != size or digest.hexdigest() != expected:
                raise ValueError(f"{name}: 下载文件与 SHA-256 清单不符")
        # This installer is meant to run once per checkout, outside the analysis server.
        if target.exists():
            raise ValueError(f"{name} 在下载期间已出现，请重新运行校验。")
        tmp.rename(target)
        print(f"Installed {name}")
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


def download_model(name):
    for attempt in range(3):
        try:
            fetch_model(name)
            return
        except (URLError, TimeoutError, ConnectionError) as error:
            retryable = not isinstance(error, HTTPError) or error.code in (429, 500, 502, 503, 504)
            if attempt == 2 or not retryable:
                raise SystemExit(f"{name} 下载失败。请检查网络后重试。{error}") from None
            print(f"Retrying {name} after a network error", flush=True)
            sleep(attempt+1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--positions-only", action="store_true", help="仅下载站位速览的人体检测模型")
    args = parser.parse_args()
    (ROOT / "models").mkdir(exist_ok=True)
    for model in ("yolox.onnx",) if args.positions_only else MODELS:
        download_model(model)

