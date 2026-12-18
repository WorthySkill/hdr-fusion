"""Usage:
  python main.py merge a.jpg b.jpg c.jpg --out hdr.jpg   merge your own bracket (exposure time is read from the files)
  python main.py eval
  python main.py demo
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

import hdr
from utils import caption, fit, read, row, save_gif, save_results

CHURCH = [2.0 ** -(i - 5) for i in (3, 5, 7, 9, 11)]  # relative shutter times of samples/church_*.png
SETS = {"arch": None, "church": CHURCH}


def load(name):
    return [read(p) for p in sorted(Path("samples").glob(name + "_*"))]


def exif_times(paths):
    t = []
    for p in paths:
        e = Image.open(p).getexif().get_ifd(0x8769)
        v = e.get(33434)
        if not v:
            return None
        t.append(float(v) * float(e.get(34855) or 100) / 100)
    return t


def add_ghost(images, k):
    """Paste a moving block into one exposure only, as a passer-by would leave."""
    out = [i.copy() for i in images]
    h, w = out[k].shape[:2]
    cv2.rectangle(out[k], (int(0.42 * w), int(0.72 * h)), (int(0.5 * w), int(0.93 * h)), (70, 95, 150), -1)
    return out, (slice(int(0.74 * h), int(0.91 * h)), slice(int(0.43 * w), int(0.49 * w)))


def evaluate():
    res = {}
    for name, t in SETS.items():
        im = load(name)
        est = hdr.exposure_ratios(im)
        rad = hdr.merge(im, t or est)
        L = rad.mean(2)
        res[name] = {"photos": len(im), "best_single_photo_usable_pct": round(100 * max(map(hdr.detail_share, im)), 1),
                     "merged_usable_pct": round(100 * hdr.detail_share(hdr.tonemap(rad)), 1),
                     "dynamic_range_stops": round(float(np.log2(np.percentile(L, 99.9) / np.percentile(L, 0.5))), 1)}
        if t:
            a, b = np.log2(est), np.log2(t)
            res[name]["exposure_estimate_error_stops"] = round(float(np.abs((a - a.mean()) - (b - b.mean())).mean()), 2)
    im = load("church")
    ref = np.log(hdr.merge(im, CHURCH, False) + 1e-6)
    g, box = add_ghost(im, 3)
    e = {d: float(np.abs(np.log(hdr.merge(g, CHURCH, d) + 1e-6) - ref)[box].mean()) for d in (False, True)}
    res["ghost_test"] = {"log_error_without_removal": round(e[False], 3), "log_error_with_removal": round(e[True], 3)}
    save_results(res)


def demo():
    fr = []
    for name, t in SETS.items():
        im = load(name)
        out = hdr.tonemap(hdr.merge(im, t or hdr.exposure_ratios(im)))
        for k, i in enumerate(im):
            fr.append(row([caption(fit(i, height=440), f"Exposure {k + 1} of {len(im)}"), caption(fit(out, height=440), "HDR merge, tone-mapped")], 474))
    save_gif(fr, ms=900, width=960)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["merge", "eval", "demo"])
    ap.add_argument("photos", nargs="*")
    ap.add_argument("--out", default="hdr.jpg")
    ap.add_argument("--no-deghost", action="store_true")
    a = ap.parse_args()
    if a.cmd == "merge":
        if len(a.photos) < 2:
            ap.error("give at least two exposures")
        im = hdr.align([read(p) for p in a.photos])
        t = exif_times(a.photos)
        print("exposure from EXIF" if t else "no EXIF exposure, estimating it from the pixels")
        cv2.imwrite(a.out, hdr.tonemap(hdr.merge(im, t or hdr.exposure_ratios(im), not a.no_deghost)))
        print("wrote", a.out)
    else:
        evaluate() if a.cmd == "eval" else demo()
