"""Picture comparison with the standard library only (PNG 8-bit, non-interlaced).

Frames are not deterministic (animation, time of day, particles), so a global
difference means little. Each image is cut in a grid of tiles; per tile the
mean absolute difference of luma (0..255) is taken. Two things are reported:

* ``worst`` tiles: the largest tile differences, and how many tiles are over
  the tile threshold;
* ``local`` tiles: tiles that differ much more than the picture does overall
  (tile diff - median tile diff over ``local_margin``), the signature of
  missing geometry or a wrong texture; a global shift (time of day) moves
  every tile and is not flagged.

A pair fails when the share of bad tiles is over ``max_bad_share`` or any
tile is over ``hard`` (default 60). PSNR over the whole picture is printed
for reference only.
"""
import math
import os
import struct
import zlib


class PngError(ValueError):
    pass


def read_png(path):
    """Returns (width, height, luma bytes row-major). Colour reduced to luma."""
    with open(path, "rb") as f:
        data = f.read()
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise PngError(f"{path}: not a PNG")
    pos, idat, ihdr, palette = 8, [], None, None
    while pos < len(data):
        n, kind = struct.unpack(">I4s", data[pos:pos + 8])
        body = data[pos + 8:pos + 8 + n]
        pos += 12 + n
        if kind == b"IHDR":
            ihdr = struct.unpack(">IIBBBBB", body)
        elif kind == b"PLTE":
            palette = body
        elif kind == b"IDAT":
            idat.append(body)
        elif kind == b"IEND":
            break
    if ihdr is None:
        raise PngError(f"{path}: no IHDR")
    w, h, depth, ctype, _c, _f, interlace = ihdr
    if depth != 8 or interlace != 0 or ctype not in (0, 2, 3, 4, 6):
        raise PngError(f"{path}: only 8-bit non-interlaced PNG is supported")
    bpp = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}[ctype]
    raw = zlib.decompress(b"".join(idat))
    stride = w * bpp
    if len(raw) < h * (stride + 1):
        raise PngError(f"{path}: truncated")
    rows, prev = [], bytearray(stride)
    p = 0
    for _ in range(h):
        ft = raw[p]
        line = bytearray(raw[p + 1:p + 1 + stride])
        p += stride + 1
        if ft == 1:
            for i in range(bpp, stride):
                line[i] = (line[i] + line[i - bpp]) & 255
        elif ft == 2:
            for i in range(stride):
                line[i] = (line[i] + prev[i]) & 255
        elif ft == 3:
            for i in range(stride):
                a = line[i - bpp] if i >= bpp else 0
                line[i] = (line[i] + ((a + prev[i]) >> 1)) & 255
        elif ft == 4:
            for i in range(stride):
                a = line[i - bpp] if i >= bpp else 0
                b = prev[i]
                c = prev[i - bpp] if i >= bpp else 0
                pa, pb, pc = abs(b - c), abs(a - c), abs(a + b - 2 * c)
                pr = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
                line[i] = (line[i] + pr) & 255
        elif ft != 0:
            raise PngError(f"{path}: filter {ft}")
        rows.append(line)
        prev = line
    luma = bytearray(w * h)
    for y, line in enumerate(rows):
        o = y * w
        if ctype == 0 or ctype == 4:
            luma[o:o + w] = line[0::bpp]
        elif ctype == 3:
            if palette is None:
                raise PngError(f"{path}: no palette")
            for x in range(w):
                i = line[x] * 3
                luma[o + x] = (299 * palette[i] + 587 * palette[i + 1] + 114 * palette[i + 2]) // 1000
        else:
            r, g, b = line[0::bpp], line[1::bpp], line[2::bpp]
            luma[o:o + w] = bytes((299 * r[x] + 587 * g[x] + 114 * b[x]) // 1000 for x in range(w))
    return w, h, bytes(luma)


def write_png_gray(path, w, h, luma):
    """Test helper: an 8-bit grayscale PNG."""
    def chunk(k, d):
        c = struct.pack(">I", len(d)) + k + d
        return c + struct.pack(">I", zlib.crc32(k + d) & 0xFFFFFFFF)
    raw = b"".join(b"\x00" + bytes(luma[y * w:(y + 1) * w]) for y in range(h))
    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 0, 0, 0, 0))
                + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


def tile_diffs(a, b, w, h, cols, rows, step=2):
    """Mean |a-b| per tile (row-major list), sampling every ``step`` pixel."""
    sums = [0] * (cols * rows)
    counts = [0] * (cols * rows)
    for y in range(0, h, step):
        ty = min(rows - 1, y * rows // h)
        ra, rb = a[y * w:(y + 1) * w], b[y * w:(y + 1) * w]
        for tx in range(cols):
            x0, x1 = tx * w // cols, (tx + 1) * w // cols
            sa, sb = ra[x0:x1:step], rb[x0:x1:step]
            sums[ty * cols + tx] += sum(map(abs, map(int.__sub__, sa, sb)))
            counts[ty * cols + tx] += len(sa)
    return [s / c if c else 0.0 for s, c in zip(sums, counts)]


def psnr(a, b, step=4):
    sa, sb = a[::step], b[::step]
    mse = sum((x - y) ** 2 for x, y in zip(sa, sb)) / max(1, len(sa))
    return float("inf") if mse == 0 else 10 * math.log10(255 * 255 / mse)


def compare_images(pa, pb, cols=16, rows=9, tile_threshold=12.0, local_margin=12.0,
                   hard=60.0, max_bad_share=0.02, step=2):
    wa, ha, la = read_png(pa)
    wb, hb, lb = read_png(pb)
    if (wa, ha) != (wb, hb):
        return {"a": pa, "b": pb, "status": "FAIL", "reason": f"size {wa}x{ha} vs {wb}x{hb}"}
    d = tile_diffs(la, lb, wa, ha, cols, rows, step)
    med = sorted(d)[len(d) // 2]
    bad = [i for i, v in enumerate(d) if v > tile_threshold]
    local = [i for i, v in enumerate(d) if v - med > local_margin]
    worst = sorted(range(len(d)), key=lambda i: -d[i])[:5]
    flagged = set(bad) | set(local)
    fail = len(flagged) / len(d) > max_bad_share or max(d) > hard
    return {"a": pa, "b": pb, "status": "FAIL" if fail else "PASS", "mean": sum(d) / len(d),
            "median_tile": med, "worst": [(i % cols, i // cols, round(d[i], 1)) for i in worst],
            "bad_tiles": len(bad), "local_tiles": len(local), "tiles": len(d),
            "psnr": psnr(la, lb, 4 * step)}


def list_pngs(path):
    if os.path.isfile(path):
        return [path]
    return sorted(os.path.join(path, f) for f in os.listdir(path) if f.lower().endswith(".png"))


def compare_sets(dir_a, dir_b, **kw):
    """Pairs by sorted order (same route timestamps); a count mismatch fails."""
    fa, fb = list_pngs(dir_a), list_pngs(dir_b)
    results = []
    if len(fa) != len(fb):
        results.append({"a": dir_a, "b": dir_b, "status": "FAIL",
                        "reason": f"{len(fa)} pictures vs {len(fb)}"})
    for pa, pb in zip(fa, fb):
        try:
            results.append(compare_images(pa, pb, **kw))
        except (PngError, OSError, zlib.error) as e:
            results.append({"a": pa, "b": pb, "status": "FAIL", "reason": str(e)})
    return results
