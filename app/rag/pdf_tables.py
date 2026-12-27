"""Recover rectangular tables conservatively from vector cells or raster rules."""

import re
from collections import defaultdict


def flatten(rows):
    """Carry stacked headers over the columns of the first full data row."""
    if len(rows) < 3 or not rows[0] or any(len(row) != len(rows[0]) for row in rows):
        return None
    start = 1
    while start < len(rows) and rows[start][0] is None:
        start += 1
    if start >= len(rows):
        return None
    indices = [i for i, v in enumerate(rows[start]) if v is not None]
    if len(indices) < 2 or indices[0] != 0:
        return None
    labels = []
    for a, b in zip(indices, indices[1:] + [len(rows[0])], strict=True):
        parts = []
        for level, row in enumerate(rows[:start]):
            cells = row[a:b]
            # A horizontal parent above several subcolumns is recorded
            # only at its left edge. Do not propagate vertical blanks.
            if level == 0 and a and all(v is None for v in cells):
                cells = [next((v for v in reversed(row[:a]) if v is not None), "")]
            parts.extend(" ".join(cell.split()) for cell in cells if cell)
        label = " ".join(parts)
        if not label or len(label) > 85 or not any(c.isalpha() for c in label):
            return None
        labels.append(label)
    if len(set(labels)) != len(labels):
        return None
    result = []
    for row in rows[start:]:
        if indices != [i for i, v in enumerate(row) if v is not None]:
            return None
        values = [" ".join(row[i].split()) for i in indices]
        if not any(values):
            return None
        result.append((labels, values))
    return result


def ruled_grids(image):
    """Find closed, straight raster grids. Ignore isolated page rules."""
    from PIL import Image

    def runs(im):
        pixels = im.point(lambda v: 0 if v < 145 else 255).tobytes()
        for m in re.finditer(b"\x00{100,}", pixels):
            line, x = divmod(m.start(), im.width)
            if x + len(m[0]) <= im.width:
                yield line, x, x + len(m[0])

    def unique(lines):
        result = []
        for line in sorted(lines):
            if not result or line - result[-1] > 6:
                result.append(line)
        return result

    groups = defaultdict(list)
    for y, left, right in runs(image):
        groups[left, right].append(y)
    vertical = list(runs(image.transpose(Image.Transpose.TRANSPOSE)))
    for (left, right), ys in groups.items():
        ys = unique(ys)
        if len(ys) < 4:
            continue
        xs = unique(
            x
            for x, top, bottom in vertical
            if left <= x <= right and abs(top - ys[0]) < 6 and abs(bottom - ys[-1]) < 6
        )
        if len(xs) >= 3 and xs[0] - left < 6 and right - xs[-1] < 6:
            yield xs, ys
