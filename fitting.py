"""Geometric fitting over a traced contour: what turns a "traced" result into a "drawn" one.

Each closed contour (dense points + corners detected by potrace) becomes:
  - exact straight lines where the edge is straight (least squares, snapped to horizontal/vertical
    when it's off by less than ~1.2°),
  - sharp corners at the intersection of two lines (also where the pixelation had rounded a corner
    into a short curve),
  - smooth cubic curves (Schneider's algorithm) where it curves, tangent to the adjacent lines,
  - perfect circles when the whole contour is one.
All distances are in pixels of the original image.
"""
import math

import numpy as np

SPACING = 0.35   # distance between samples of the contour
SNAP_DEG = 1.2   # lines this close to horizontal/vertical are aligned exactly
KAPPA_WIN = 4.0  # window (px) for measuring curvature
KAPPA_LINE = 0.02  # curvature below this (radius > ~50 px) counts as straight
MIN_LINE = 4.0   # minimum length of a line (px)


# ---------------------------------------------------------------- sampling

def _bezier(p0, p1, p2, p3, t):
    t = t[:, None]
    mt = 1 - t
    return mt ** 3 * p0 + 3 * mt * mt * t * p1 + 3 * mt * t * t * p2 + t ** 3 * p3


def sample_potrace(curve, k):
    """potrace curve -> (points (N,2) in original px, indices of the corners)."""
    pts, corners = [], []
    cur = np.array([curve.start_point.x, curve.start_point.y]) * k

    def line_to(p):
        n = max(1, int(np.linalg.norm(p - cur) / SPACING))
        pts.extend(cur + (p - cur) * (np.arange(1, n + 1) / n)[:, None])

    for seg in curve.segments:
        end = np.array([seg.end_point.x, seg.end_point.y]) * k
        if seg.is_corner:
            c = np.array([seg.c.x, seg.c.y]) * k
            line_to(c)
            corners.append(len(pts) - 1)
            cur = c
            line_to(end)
        else:
            c1 = np.array([seg.c1.x, seg.c1.y]) * k
            c2 = np.array([seg.c2.x, seg.c2.y]) * k
            length = np.linalg.norm(c1 - cur) + np.linalg.norm(c2 - c1) + np.linalg.norm(end - c2)
            n = max(2, int(length / SPACING))
            pts.extend(_bezier(cur, c1, c2, end, np.arange(1, n + 1) / n))
        cur = end
    pts = np.array(pts)
    # the last point repeats the start: drop it (the contour is closed)
    if len(pts) > 1 and np.linalg.norm(pts[-1] - pts[0]) < 1e-6:
        pts = pts[:-1]
        corners = [c % len(pts) for c in corners]
    return pts, sorted(set(corners))


# ---------------------------------------------------------------- primitives

def _unit(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-12 else v


def _axis(P):
    """Principal direction of a point cloud in closed form (without BLAS: on this
    Mac numpy's matmul returns spurious NaN with small matrices)."""
    c = P.mean(0)
    X = P - c
    sxx, syy, sxy = (X[:, 0] ** 2).sum(), (X[:, 1] ** 2).sum(), (X[:, 0] * X[:, 1]).sum()
    th = 0.5 * math.atan2(2 * sxy, sxx - syy)
    return c, X, np.array([math.cos(th), math.sin(th)])


def fit_line(P):
    """Least-squares line: (point, unit direction), oriented along the travel."""
    c, _, d = _axis(P)
    if np.dot(P[-1] - P[0], d) < 0:
        d = -d
    ang = math.degrees(math.atan2(d[1], d[0])) % 90
    if min(ang, 90 - ang) < SNAP_DEG:  # aligned to the axes
        d = _unit(np.round(d))
    return c, d


def line_dev(P):
    _, X, d = _axis(P)
    return np.abs(X[:, 0] * -d[1] + X[:, 1] * d[0]).max()


def fit_circle(P):
    """Algebraic circle (Kåsa) via normal equations: (center, radius, max deviation)."""
    x, y = P[:, 0], P[:, 1]
    z = x * x + y * y
    n = len(P)
    M = np.array([[(x * x).sum(), (x * y).sum(), x.sum()],
                  [(x * y).sum(), (y * y).sum(), y.sum()],
                  [x.sum(), y.sum(), n]], float)
    v = np.array([(x * z).sum(), (y * z).sum(), z.sum()])
    try:
        a, b, cc = np.linalg.solve(M, v)
    except np.linalg.LinAlgError:
        return np.zeros(2), 0.0, np.inf
    c = np.array([a / 2, b / 2])
    r = math.sqrt(max(cc + c[0] ** 2 + c[1] ** 2, 0))
    return c, r, np.abs(np.hypot(x - c[0], y - c[1]) - r).max()


def intersect(p1, d1, p2, d2):
    cross = d1[0] * d2[1] - d1[1] * d2[0]
    if abs(cross) < 0.08:  # almost parallel
        return None
    t = ((p2[0] - p1[0]) * d2[1] - (p2[1] - p1[1]) * d2[0]) / cross
    return p1 + t * d1


def project(p, c, d):
    return c + np.dot(p - c, d) * d


# ---------------------------------------------------------------- curves (Schneider)

def _gen_bezier(P, u, t1, t2):
    p0, p3 = P[0], P[-1]
    A1 = (3 * (1 - u) ** 2 * u)[:, None] * t1
    A2 = (3 * (1 - u) * u ** 2)[:, None] * t2
    C = np.array([[(A1 * A1).sum(), (A1 * A2).sum()], [(A1 * A2).sum(), (A2 * A2).sum()]])
    base = _bezier(p0, p0, p3, p3, u)
    tmp = P - base
    X = np.array([(A1 * tmp).sum(), (A2 * tmp).sum()])
    det = C[0, 0] * C[1, 1] - C[0, 1] * C[1, 0]
    seg = np.linalg.norm(p3 - p0)
    a1 = a2 = 0.0
    if abs(det) > 1e-12:
        a1 = (X[0] * C[1, 1] - X[1] * C[0, 1]) / det
        a2 = (C[0, 0] * X[1] - C[1, 0] * X[0]) / det
    if a1 < 1e-6 * seg or a2 < 1e-6 * seg or a1 > 3 * seg or a2 > 3 * seg:
        a1 = a2 = seg / 3
    return p0, p0 + t1 * a1, p3 + t2 * a2, p3


def _max_err(P, bez, u):
    d = np.linalg.norm(_bezier(*bez, u) - P, axis=1)
    i = int(np.argmax(d[1:-1])) + 1 if len(P) > 2 else 0
    return d[i], i


def _reparam(P, bez, u):
    p0, p1, p2, p3 = bez
    q = _bezier(p0, p1, p2, p3, u)
    uu = u[:, None]
    q1 = 3 * ((1 - uu) ** 2 * (p1 - p0) + 2 * (1 - uu) * uu * (p2 - p1) + uu ** 2 * (p3 - p2))
    q2 = 6 * ((1 - uu) * (p2 - 2 * p1 + p0) + uu * (p3 - 2 * p2 + p1))
    num = ((q - P) * q1).sum(1)
    den = (q1 * q1).sum(1) + ((q - P) * q2).sum(1)
    with np.errstate(all="ignore"):
        nu = np.where(np.abs(den) > 1e-12, u - num / den, u)
    return np.clip(nu, 0, 1)


def fit_cubic(P, t1, t2, tol, depth=0):
    """Schneider: list of (p0,p1,p2,p3). t1 = tangent leaving P[0]; t2 = tangent leaving P[-1] backward."""
    if len(P) <= 2:
        d = np.linalg.norm(P[-1] - P[0]) / 3
        return [(P[0], P[0] + t1 * d, P[-1] + t2 * d, P[-1])]
    dist = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    if dist[-1] < 1e-9:
        return []
    u = dist / dist[-1]
    bez = _gen_bezier(P, u, t1, t2)
    err, split = _max_err(P, bez, u)
    if err <= tol:
        return [bez]
    if err <= tol * 4:
        for _ in range(6):
            u = _reparam(P, bez, u)
            bez = _gen_bezier(P, u, t1, t2)
            err, split = _max_err(P, bez, u)
            if err <= tol:
                return [bez]
    if depth > 14 or len(P) < 5:
        return [bez]
    split = min(max(split, 2), len(P) - 3)
    tc = _unit(P[split - 1] - P[split + 1])
    return (fit_cubic(P[:split + 1], t1, tc, tol, depth + 1)
            + fit_cubic(P[split:], -tc, t2, tol, depth + 1))


def _end_tangent(P, backward=False):
    k = min(len(P) - 1, max(2, int(1.5 / SPACING)))
    return _unit(P[-1 - k] - P[-1]) if backward else _unit(P[k] - P[0])


def _surrounds(pts, c, max_gap_deg=20):
    """The points go all the way around the center (no gap > 20°). A thin arc or crescent
    also lies close to a circle, but only covers a slice of it: it must NOT become a full circle."""
    ang = np.sort(np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0]))
    gaps = np.diff(np.r_[ang, ang[0] + 2 * np.pi])
    return gaps.max() <= math.radians(max_gap_deg)


def circle_ops(c, r):
    k = 0.5522847498 * r
    x, y = c
    return [("M", x + r, y), ("C", x + r, y + k, x + k, y + r, x, y + r),
            ("C", x - k, y + r, x - r, y + k, x - r, y), ("C", x - r, y - k, x - k, y - r, x, y - r),
            ("C", x + k, y - r, x + r, y - k, x + r, y), ("Z",)]


# ---------------------------------------------------------------- full contour

def refine_loop(pts, corners, tol, gap, line_tol=None):
    """Closed contour -> path commands [("M",x,y), ("L",x,y), ("C",...), ("Z",)].
    tol: max curve error; gap: max length of a rounding that becomes a sharp corner (0 = never)."""
    line_tol = line_tol or max(tol, 0.3)
    N = len(pts)
    if N < 6:
        return [("M", *pts[0])] + [("L", *p) for p in pts[1:]] + [("Z",)]

    # perfect circle?
    if not corners and N >= 16:
        c, r, dev = fit_circle(pts)
        if r > 1.5 and dev <= max(tol * 1.2, min(0.02 * r, 1.0)) and _surrounds(pts, c):
            return circle_ops(c, r)

    # start at a corner, or at the point of greatest curvature
    if corners:
        s = corners[0]
    else:
        k = max(2, int(1.5 / SPACING))
        a = _unit_rows(np.roll(pts, -k, 0) - pts)
        b = _unit_rows(pts - np.roll(pts, k, 0))
        s = int(np.argmin((a * b).sum(1)))
    pts = np.roll(pts, -s, 0)
    hard = sorted({(c - s) % N for c in corners} | {0, N})
    A = np.vstack([pts, pts[:1]])  # closed: A[N] == A[0]
    seglen = np.r_[0, np.cumsum(np.linalg.norm(np.diff(A, axis=0), axis=1))]

    # 1) straight runs: they are born where the curvature is ~0 (a gentle arc is NOT a line)
    #    and grow to their real ends; they never cross potrace's corners
    w = max(3, int(KAPPA_WIN / SPACING))
    fwd = _unit_rows(np.roll(pts, -w, 0) - pts)
    bwd = _unit_rows(pts - np.roll(pts, w, 0))
    turn = np.arccos(np.clip((fwd * bwd).sum(1), -1, 1))
    flat = np.r_[turn / KAPPA_WIN < KAPPA_LINE, False]  # index N (closure) never seeds a line
    elems = []  # [kind, i0, i1]
    for a, b in zip(hard[:-1], hard[1:]):
        runs, i = [], a
        while i < b:  # flat runs long enough
            if not flat[i]:
                i += 1
                continue
            j = i
            while j + 1 <= b and flat[j + 1]:
                j += 1
            if seglen[j] - seglen[i] >= MIN_LINE:
                if line_dev(A[i:j + 1]) <= line_tol:
                    runs.append([i, j])
                else:  # a wobble at one end: seed in the center and let _extend grow it
                    c, h = (i + j) // 2, max(2, int(MIN_LINE / SPACING / 2))
                    if line_dev(A[c - h:c + h + 1]) <= line_tol:
                        runs.append([c - h, c + h])
            i = j + 1
        # extend each run up to where it stops being straight
        for n, r in enumerate(runs):
            lo_lim = runs[n - 1][1] if n else a
            hi_lim = runs[n + 1][0] if n + 1 < len(runs) else b
            r[1] = _extend(A, r[0], r[1], hi_lim, line_tol, +1)
            r[0] = _extend(A, r[1], r[0], lo_lim, line_tol, -1)
        runs = [r for r in runs if is_line(A[r[0]:r[1] + 1], line_tol)]  # a gentle arc is not a facet
        start = a
        for i0, i1 in runs:
            if i0 > start:
                elems.append(["C", start, i0])
            elems.append(["L", i0, i1])
            start = i1
        if start < b:
            elems.append(["C", start, b])
    if not elems:
        return [("M", *A[0]), ("Z",)]
    merged = [elems[0]]
    for e in elems[1:]:  # two lines in a row that are really one
        q = merged[-1]
        if e[0] == q[0] == "L" and q[2] == e[1] and q[2] not in hard and line_dev(A[q[1]:e[2] + 1]) <= line_tol:
            q[2] = e[2]
        else:
            merged.append(e)
    elems = merged

    lines = {n: fit_line(A[e[1]:e[2] + 1]) for n, e in enumerate(elems) if e[0] == "L"}
    hard_set = set(hard)

    # 2) short curves (one or several, even across potrace corners) between two lines
    #    that turn sharply = a pixelated corner: it is replaced by the intersection
    m = len(elems)
    if gap > 0 and m > 2:
        for p in range(m):
            if elems[p][0] != "L":
                continue
            q, length, mids = (p + 1) % m, 0.0, []
            while elems[q][0] == "C" and q != p:
                length += seglen[elems[q][2]] - seglen[elems[q][1]]
                mids.append(q)
                q = (q + 1) % m
            if not mids or q == p or elems[q][0] != "L" or length > gap * 12:
                continue
            d1, d2 = lines[p][1], lines[q][1]
            if np.dot(d1, d2) > math.cos(math.radians(15)):
                continue
            x = intersect(*lines[p], *lines[q])
            if x is None:
                continue
            i0, i1 = elems[mids[0]][1], elems[mids[-1]][2]
            P = A[np.arange(i0, i1 + (N if i1 <= i0 else 0) + 1) % N]
            # the curve must follow the two lines up to the corner: only its tip (radius <= gap)
            # deviates. Then it's a rounding from pixelation, not a real curve.
            a0, b0 = project(P[0], *lines[p]), project(P[-1], *lines[q])
            if np.dot(x - a0, d1) < -0.5 or np.dot(b0 - x, d2) < -0.5:
                continue
            dev = np.minimum(_seg_dist(P, a0, x), _seg_dist(P, x, b0)).max()
            if dev <= max(0.6, gap * 0.35) and np.linalg.norm(P - x, axis=1).min() <= gap:
                for k in mids:
                    elems[k][0] = "X"
    elems = [e for e in elems if e[0] != "X"]
    lines = {n: fit_line(A[e[1]:e[2] + 1]) for n, e in enumerate(elems) if e[0] == "L"}
    m = len(elems)

    # 3) junction points between consecutive elements
    def junction(n):
        """Point where elems[n] ends and elems[n+1] starts."""
        e, f = elems[n], elems[(n + 1) % m]
        idx = e[2] % N
        p = A[idx]
        if n in lines and (n + 1) % m in lines and m > 1:
            x = intersect(*lines[n], *lines[(n + 1) % m])
            i0, i1 = e[2] % N, f[1] % N  # differ if a rounding between them was removed
            seg = A[np.arange(i0, i1 + (N if i1 < i0 else 0) + 1) % N]
            if x is not None and np.linalg.norm(seg - x, axis=1).min() <= max(gap * 1.5 + 1, 3):
                return x
            return (project(p, *lines[n]) + project(p, *lines[(n + 1) % m])) / 2
        if n in lines:
            return project(p, *lines[n])
        if (n + 1) % m in lines:
            return project(p, *lines[(n + 1) % m])
        return p

    J = [junction(n) for n in range(m)]
    ops = [("M", *J[-1])]
    for n, e in enumerate(elems):
        start, end = J[n - 1], J[n]
        if e[0] == "L":
            ops.append(("L", *end))
            continue
        P = np.vstack([start, A[e[1] + 1:e[2]], end]) if e[2] - e[1] > 1 else np.vstack([start, end])
        prev, nxt = (n - 1) % m, (n + 1) % m
        smooth_start = e[1] % N not in hard_set or (e[1] == 0 and not corners)
        smooth_end = e[2] % N not in hard_set or (e[2] == N and not corners)
        if prev in lines and smooth_start:
            t1 = lines[prev][1]
        elif smooth_start and e[1] == 0 and not corners:
            t1 = _unit(A[min(N, 3)] - A[N - 3])  # closure without corner: centered tangent
        else:
            t1 = _end_tangent(P)
        if nxt in lines and smooth_end:
            t2 = -lines[nxt][1]
        elif smooth_end and e[2] == N and not corners:
            t2 = -_unit(A[min(N, 3)] - A[N - 3])
        else:
            t2 = _end_tangent(P, backward=True)
        for b in fit_cubic(P, t1, t2, tol):
            ops.append(("C", *b[1], *b[2], *b[3]))
    ops.append(("Z",))
    return ops


def _unit_rows(V):
    n = np.linalg.norm(V, axis=1, keepdims=True)
    return V / np.maximum(n, 1e-12)


def is_line(Q, tol):
    """Straight if it deviates little AND a circle doesn't explain it clearly better (that
    would be a gentle curve, which should not be chopped into segments)."""
    ld = line_dev(Q)
    if ld > tol:
        return False
    if len(Q) < 10:
        return True
    _, r, cd = fit_circle(Q)
    angle = np.linalg.norm(Q[-1] - Q[0]) / max(r, 1e-9)  # radians the arc subtends
    # a real arc: the circle explains it much better AND it turns > ~8° (a straight edge
    # bowed by JPEG noise fits a giant circle that barely turns)
    return not (angle > 0.14 and ld - cd > 0.06 and cd < 0.6 * ld)


def _extend(A, fixed, moving, limit, tol, step):
    """Moves the `moving` end toward `limit` while A[fixed..moving] stays straight (binary search)."""
    seg = lambda m: A[min(fixed, m):max(fixed, m) + 1]
    lo, hi = moving, limit
    if line_dev(seg(hi)) <= tol:
        return hi
    while abs(hi - lo) > 1:
        mid = (lo + hi) // 2
        if line_dev(seg(mid)) <= tol:
            lo = mid
        else:
            hi = mid
    return lo


def _grow_line(A, i, b, min_pts, tol):
    """Longest j <= b such that A[i..j] is a straight line."""
    j0 = i + min_pts
    if j0 > b or not is_line(A[i:j0 + 1], tol):
        return None
    lo, step = j0, min_pts
    hi = None
    while True:  # exponential growth then binary search
        cand = min(b, lo + step)
        if is_line(A[i:cand + 1], tol):
            lo = cand
            if cand == b:
                return b
            step *= 2
        else:
            hi = cand
            break
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if is_line(A[i:mid + 1], tol):
            lo = mid
        else:
            hi = mid
    return lo


def reverse_ops(ops):
    """Same closed contour traveled backward (to use it as a hole)."""
    out, pts, segs = [], None, []
    for o in ops + [("M",)]:
        if o[0] == "M":
            if segs:
                out.append(("M", *segs[-1][-1]))
                for start, kind, ctrl, _end in reversed([(a, k, c, b) for a, k, c, b in
                                                        _with_start(pts, segs)]):
                    out.append(("L", *start) if kind == "L" else ("C", *ctrl[1], *ctrl[0], *start))
                out.append(("Z",))
            pts, segs = (o[1:] if len(o) > 1 else None), []
        elif o[0] == "L":
            segs.append(("L", None, o[1:3]))
        elif o[0] == "C":
            segs.append(("C", (o[1:3], o[3:5]), o[5:7]))
    return out


def _with_start(p0, segs):
    cur = p0
    for kind, ctrl, end in segs:
        yield cur, kind, ctrl, end
        cur = end


def _seg_dist(P, a, b):
    ab = b - a
    t = np.clip(((P - a) @ ab) / max(ab @ ab, 1e-12), 0, 1) if ab @ ab > 1e-12 else np.zeros(len(P))
    return np.linalg.norm(P - (a + t[:, None] * ab), axis=1)
