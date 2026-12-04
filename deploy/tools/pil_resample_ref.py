"""
Reference re-implementation of Pillow's 8-bit BICUBIC resize (Resample.c) and
torchvision's Resize(256)+CenterCrop(224) geometry, in plain integer/float
steps that map 1:1 onto the Kotlin port in
deploy/android/app/src/main/java/org/mobilefcmvit/busi/Preprocess.kt.
Run as a script to check bit-exactness against PIL on real images.
"""
import math
import sys

import numpy as np

PRECISION_BITS = 32 - 8 - 2


def bicubic(x, a=-0.5):
    x = abs(x)
    if x < 1.0:
        return ((a + 2.0) * x - (a + 3.0)) * x * x + 1
    if x < 2.0:
        return (((x - 5) * x + 8) * x - 4) * a
    return 0.0


def coeffs(in_size, out_size):
    scale = in_size / out_size
    fscale = max(scale, 1.0)
    support = 2.0 * fscale
    ksize = int(math.ceil(support)) * 2 + 1
    bounds, kk = [], []
    for xx in range(out_size):
        center = (xx + 0.5) * scale
        ss = 1.0 / fscale
        xmin = max(int(center - support + 0.5), 0)
        xmax = min(int(center + support + 0.5), in_size) - xmin
        k = [bicubic((x + xmin - center + 0.5) * ss) for x in range(xmax)]
        ww = sum(k)
        k = [w / ww if ww != 0.0 else w for w in k]
        ki = [int(-0.5 + w * (1 << PRECISION_BITS)) if w < 0 else int(0.5 + w * (1 << PRECISION_BITS)) for w in k]
        bounds.append((xmin, xmax))
        kk.append(ki)
    return bounds, kk


def clip8(v):
    if v >= (1 << PRECISION_BITS) << 8:
        return 255
    if v <= 0:
        return 0
    return v >> PRECISION_BITS


def resize(img, out_w, out_h):
    """img: uint8 array (H, W, 3). Horizontal pass, then vertical (as Pillow)."""
    h, w, _ = img.shape
    tmp = img
    if out_w != w:
        b, k = coeffs(w, out_w)
        tmp = np.zeros((h, out_w, 3), np.uint8)
        src = img.astype(np.int64)
        for xx in range(out_w):
            xmin, n = b[xx]
            acc = np.full((h, 3), 1 << (PRECISION_BITS - 1), np.int64)
            for x in range(n):
                acc += src[:, xmin + x, :] * k[xx][x]
            tmp[:, xx, :] = np.vectorize(clip8)(acc)
    out = tmp
    if out_h != h:
        b, k = coeffs(h, out_h)
        out = np.zeros((out_h, out_w, 3), np.uint8)
        src = tmp.astype(np.int64)
        for yy in range(out_h):
            ymin, n = b[yy]
            acc = np.full((out_w, 3), 1 << (PRECISION_BITS - 1), np.int64)
            for y in range(n):
                acc += src[ymin + y, :, :] * k[yy][y]
            out[yy, :, :] = np.vectorize(clip8)(acc)
    return out


def resize_short_crop(img, short=256, crop=224):
    h, w, _ = img.shape
    if w <= h:
        nw, nh = short, int(short * h / w)
    else:
        nw, nh = int(short * w / h), short
    r = resize(img, nw, nh)
    top = int(round((nh - crop) / 2.0))   # Python round = half-to-even (Kotlin Math.rint)
    left = int(round((nw - crop) / 2.0))
    return r[top:top + crop, left:left + crop]


if __name__ == '__main__':
    from PIL import Image
    import torchvision.transforms as T
    ref = T.Compose([T.Resize(256, interpolation=T.InterpolationMode.BICUBIC), T.CenterCrop(224)])
    paths = sys.argv[1:]
    bad = 0
    for p in paths:
        im = Image.open(p).convert('RGB')
        a = np.asarray(ref(im))
        b = resize_short_crop(np.asarray(im))
        d = int(np.abs(a.astype(int) - b.astype(int)).max())
        bad += d != 0
        print(f'{p.split("/")[-1]:28s} {im.size} maxdiff={d}')
    print('BIT-EXACT' if bad == 0 else f'{bad} images differ')
