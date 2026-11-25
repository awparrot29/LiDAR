"""Turn a Stray Scanner recording into a LidarGait session folder.

The iPhone app only processes what it has just recorded, and its pipeline reads
the raw capture files (depth.bin, confidence.bin), not the PNGs in a Stray
Scanner zip. This writes those files plus a session.json, so the app's real
Swift pipeline (mac_runner/) can run on any Stray Scanner recording. The repo's
example/sample_session.zip is the obvious one: it lets the iPhone pipeline and
the web app be compared on the same walk.

    python3 stray_to_session.py example/sample_session.zip /tmp/sample_session

Standard library only, so it runs on a Mac with no numpy. Follows the web app's
rules for Stray Scanner input: hidden files are skipped, the session is found by
locating rgb.mp4 (iOS zips carry a __MACOSX sibling), and depth and confidence
are paired by filename, never by list position.
"""
import argparse
import json
import os
import shutil
import struct
import sys
import tempfile
import zipfile
import zlib
from datetime import datetime, timezone


def read_gray_png(path):
    """Pixels of an 8- or 16-bit greyscale PNG, row-major, as a flat list."""
    data = open(path, "rb").read()
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError(f"not a PNG: {path}")
    pos, idat, width, height, depth = 8, b"", None, None, None
    while pos < len(data):
        length = struct.unpack(">I", data[pos:pos + 4])[0]
        kind = data[pos + 4:pos + 8]
        chunk = data[pos + 8:pos + 8 + length]
        if kind == b"IHDR":
            width, height, depth, colour = struct.unpack(">IIBB", chunk[:10])
            if colour != 0 or depth not in (8, 16):
                raise ValueError(f"{path}: expected 8/16-bit greyscale, got type {colour} depth {depth}")
        elif kind == b"IDAT":
            idat += chunk
        elif kind == b"IEND":
            break
        pos += 12 + length

    raw = zlib.decompress(idat)
    bpp = depth // 8
    stride = width * bpp
    prev = bytearray(stride)
    out = []
    i = 0
    for _ in range(height):
        filt = raw[i]
        i += 1
        line = bytearray(raw[i:i + stride])
        i += stride
        if filt == 1:
            for k in range(bpp, stride):
                line[k] = (line[k] + line[k - bpp]) & 255
        elif filt == 2:
            for k in range(stride):
                line[k] = (line[k] + prev[k]) & 255
        elif filt == 3:
            for k in range(stride):
                a = line[k - bpp] if k >= bpp else 0
                line[k] = (line[k] + ((a + prev[k]) >> 1)) & 255
        elif filt == 4:
            for k in range(stride):
                a = line[k - bpp] if k >= bpp else 0
                b = prev[k]
                c = prev[k - bpp] if k >= bpp else 0
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                line[k] = (line[k] + (a if pa <= pb and pa <= pc else b if pb <= pc else c)) & 255
        out.extend(struct.unpack(">%dH" % width, bytes(line)) if bpp == 2 else line)
        prev = line
    return width, height, out


def find_session(root):
    """The folder holding rgb.mp4, ignoring macOS resource-fork folders."""
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d != "__MACOSX" and not d.startswith(".")]
        if "rgb.mp4" in filenames:
            return dirpath
    raise SystemExit("no rgb.mp4 found: not a Stray Scanner recording")


def pngs(folder):
    if not os.path.isdir(folder):
        return {}
    return {f: os.path.join(folder, f) for f in os.listdir(folder)
            if f.endswith(".png") and not f.startswith(".")}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("source", help="Stray Scanner zip or folder")
    ap.add_argument("out", help="session folder to create")
    ap.add_argument("--fps", type=float, default=None,
                    help="capture rate; default: the source's session.json if it has one, else 60")
    ap.add_argument("--rgb-size", default="1920x1440", help="RGB frame size the intrinsics refer to")
    args = ap.parse_args()

    work = None
    src = args.source
    if zipfile.is_zipfile(src):
        work = tempfile.mkdtemp(prefix="stray_")
        with zipfile.ZipFile(src) as z:
            for name in z.namelist():
                target = os.path.realpath(os.path.join(work, name))
                if not target.startswith(os.path.realpath(work) + os.sep):
                    raise SystemExit(f"refusing unsafe path in zip: {name}")
            z.extractall(work)
        src = work
    session = find_session(src)

    for required in ("camera_matrix.csv", "depth"):
        if not os.path.exists(os.path.join(session, required)):
            raise SystemExit(f"missing {required}: this recording can't be processed")

    # A recording pulled off the phone is a Stray Scanner bundle plus the app's
    # own session.json and, when one was captured, the empty-room scan. Carry
    # both over: without background.bin the pipeline runs with background
    # steering off, which is not what the phone did.
    source_manifest = {}
    if os.path.exists(os.path.join(session, "session.json")):
        try:
            source_manifest = json.load(open(os.path.join(session, "session.json")))
        except ValueError:
            source_manifest = {}
    has_background = os.path.exists(os.path.join(session, "background.bin"))
    fps = args.fps or float(source_manifest.get("frameRate") or 60.0)

    depth = pngs(os.path.join(session, "depth"))
    conf = pngs(os.path.join(session, "confidence"))
    names = sorted(depth)
    missing_conf = [n for n in names if n not in conf]
    if conf and missing_conf:
        print(f"warning: {len(missing_conf)} depth frames have no confidence frame; "
              "treated as fully trusted, as the app does when confidence is absent")

    rows = [r for r in open(os.path.join(session, "camera_matrix.csv")).read().split("\n") if r.strip()]
    k = [[float(v) for v in r.split(",")] for r in rows[:3]]
    fx, fy, cx, cy = k[0][0], k[1][1], k[0][2], k[1][2]
    rgb_w, rgb_h = (int(v) for v in args.rgb_size.lower().split("x"))

    os.makedirs(args.out, exist_ok=True)
    width = height = None
    with open(os.path.join(args.out, "depth.bin"), "wb") as dbin, \
         open(os.path.join(args.out, "confidence.bin"), "wb") as cbin:
        for n, name in enumerate(names):
            w, h, d = read_gray_png(depth[name])
            if width is None:
                width, height = w, h
            elif (w, h) != (width, height):
                raise SystemExit(f"{name}: size {w}x{h} differs from {width}x{height}")
            dbin.write(struct.pack("<%dH" % (w * h), *d))
            if name in conf:
                _, _, c = read_gray_png(conf[name])
                cbin.write(bytes(c))
            else:
                cbin.write(bytes([2]) * (w * h))
            if (n + 1) % 100 == 0:
                print(f"  {n + 1}/{len(names)} frames", flush=True)

    for f in ("rgb.mp4", "camera_matrix.csv", "imu.csv", "odometry.csv", "background.bin"):
        if os.path.exists(os.path.join(session, f)):
            shutil.copy2(os.path.join(session, f), os.path.join(args.out, f))

    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    manifest = {
        "id": os.path.basename(os.path.normpath(args.out)),
        "startedAt": stamp,
        "duration": len(names) / fps,
        "frameCount": len(names),
        "frameRate": fps,
        "depthWidth": width, "depthHeight": height,
        "rgbWidth": rgb_w, "rgbHeight": rgb_h,
        "fx": fx, "fy": fy, "cx": cx, "cy": cy,
        "depthScale": 1.0,
        # Stray Scanner itself has no empty-room scan; a phone recording may.
        "hasBackground": has_background,
        "backgroundFrameCount": int(source_manifest.get("backgroundFrameCount", 45)) if has_background else 0,
        "backgroundCameraDrift": float(source_manifest.get("backgroundCameraDrift", 0)) if has_background else 0,
        # Swift's synthesized Decodable needs every key, defaults or not.
        "depthMapping": "rotate90CW",
        "depthMappingCorrelation": 0, "depthMappingPlausibility": 0,
        "depthMappingUsedFallback": False,
        "resolvedFrames": 0, "rejectionSummary": {}, "impossibleSamples": 0,
        "gapSamples": 0, "prunedJoints": 0, "relocatedSamples": 0,
        "prunedJointsByName": {}, "droppedFrames": 0,
        "importedFrom": os.path.basename(args.source),
    }
    with open(os.path.join(args.out, "session.json"), "w") as f:
        json.dump(manifest, f, indent=2)

    if work:
        shutil.rmtree(work, ignore_errors=True)
    print(f"wrote {args.out}: {len(names)} frames, depth {width}x{height}, "
          f"fx={fx:.1f}, {fps:.2f} fps, confidence {'paired by filename' if conf else 'absent'}, "
          f"empty-room scan {'included' if has_background else 'none'}")


if __name__ == "__main__":
    sys.exit(main())
