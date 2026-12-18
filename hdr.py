"""Merge an exposure bracket into one radiance map, then tone-map it. All steps written out."""
import cv2
import numpy as np

GAMMA = 2.2


def linearise(img):
    """Undo display gamma: pixel values become proportional to light."""
    return cv2.LUT(img, ((np.arange(256) / 255.0) ** GAMMA).astype(np.float32))


def weight(img):
    """Hat weight: trust mid-tones, ignore clipped and noisy ends."""
    z = np.arange(256) / 255.0
    w = np.clip(1 - np.abs(2 * z - 1) ** 4, 0, 1)
    w[:4] = w[-4:] = 0
    return cv2.LUT(img.max(2), w.astype(np.float32))


def align(images):
    """Median-threshold-bitmap alignment removes small hand shake."""
    out = [i.copy() for i in images]
    cv2.createAlignMTB(5).process(images, out)
    return out


def exposure_ratios(images):
    """Relative exposure from the pixels, for photos without EXIF data."""
    order = np.argsort([i.mean() for i in images])
    t = np.ones(len(images))
    for a, b in zip(order[:-1], order[1:]):
        A, B = images[a].astype(int), images[b].astype(int)
        ok = (A > 12) & (A < 235) & (B > 12) & (B < 235)
        la, lb = linearise(images[a])[ok], linearise(images[b])[ok]
        t[b] = t[a] * (np.median(lb / la) if ok.sum() > 200 else 4.0)
    return t / np.exp(np.log(t).mean())


def merge(images, times, deghost=True, sigma=0.25):
    """Weighted mean of radiance estimates; moving pixels follow one reference photo."""
    rad = [linearise(i) / t for i, t in zip(images, times)]
    w = [weight(i) for i in images]
    if deghost:
        ref = int(np.argmax([(x > 0.5).mean() for x in w]))
        lum = [np.log(cv2.GaussianBlur(r.mean(2), (0, 0), 2) + 1e-6) for r in rad]
        for k in range(len(images)):
            if k != ref:
                # Where both photos are well exposed they must agree on the light level.
                d = np.abs(lum[k] - lum[ref]) / sigma
                penal = np.exp(-np.clip(d - 1, 0, None) ** 2)
                trust = np.clip(cv2.GaussianBlur(w[ref], (0, 0), 2) * 4, 0, 1)
                w[k] = w[k] * (1 - trust + trust * penal)
    num = sum(r * x[..., None] for r, x in zip(rad, w))
    den = sum(w)
    # Pixels clipped everywhere: take the darkest photo if bright, the brightest photo if dark.
    lo, hi = int(np.argmin(times)), int(np.argmax(times))
    out = num / (den[..., None] + 1e-8)
    none = den < 1e-3
    bright = images[lo].max(2) > 127
    out[none & bright] = rad[lo][none & bright]
    out[none & ~bright] = rad[hi][none & ~bright]
    return out.astype(np.float32)


def tonemap(hdr, strength=0.65, saturation=0.85):
    """Local tone mapping: compress a smooth base layer, keep the detail layer (Durand and Dorsey 2002)."""
    L = hdr @ np.float32([0.0722, 0.7152, 0.2126]) + 1e-8
    lo, hi = np.percentile(L, [0.5, 99.7])
    log = np.log10(np.clip(L, max(lo, hi * 1e-5), None))
    r = max(8, min(L.shape) // 50)
    small = cv2.resize(log, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA).astype(np.float32)
    base = cv2.resize(cv2.bilateralFilter(small, 0, 0.4, r / 2), L.shape[::-1])
    detail = log - base
    b0, b1 = np.percentile(base, [1, 99.5])
    target = min(1.0, 2.0 * strength / max(b1 - b0, 1e-3))
    out = 10 ** ((base - b1) * target + detail)
    img = (hdr / L[..., None]).clip(0, 8) ** saturation * out[..., None]
    img = img / np.percentile(img, 99)
    return np.uint8(255 * np.clip(img, 0, 1) ** (1 / GAMMA))


def detail_share(img):
    """Share of the picture that is neither crushed black nor blown out."""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return float(((g > 15) & (g < 245) & (img.max(2) < 253)).mean())
