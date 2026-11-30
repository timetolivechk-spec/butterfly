"""Procedural textures for the robotic alien butterfly wings.
Outputs assets/wings.npz with, per wing kind ('fore','hind'):
  T1 = premult colorA (3) + alpha
  T2 = premult colorB (3) + premult metal
  T3 = premult emission (3) + premult phase
and plane extents (x0,x1,z0,z1).
"""
import numpy as np, cv2, colorsys, math, os

OUT = os.path.join(os.path.dirname(__file__), 'assets')
os.makedirs(OUT, exist_ok=True)


def smoothstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def cr_closed(pts, n=60):
    pts = np.asarray(pts, float)
    N = len(pts)
    out = []
    for i in range(N):
        p0, p1, p2, p3 = pts[(i - 1) % N], pts[i], pts[(i + 1) % N], pts[(i + 2) % N]
        for s in np.linspace(0, 1, n, endpoint=False):
            s2, s3 = s * s, s * s * s
            out.append(0.5 * ((2 * p1) + (-p0 + p2) * s + (2 * p0 - 5 * p1 + 4 * p2 - p3) * s2
                              + (-p0 + 3 * p1 - 3 * p2 + p3) * s3))
    return np.array(out)


def vnoise(H, W, scale, rng):
    scale = max(scale, 2.0)
    gh, gw = int(H / scale) + 3, int(W / scale) + 3
    g = rng.random((gh, gw)).astype(np.float32)
    up = cv2.resize(g, (int(gw * scale), int(gh * scale)), interpolation=cv2.INTER_CUBIC)
    o = int(scale)
    return up[o:o + H, o:o + W]


def fbm2(H, W, scale, rng, octaves=5):
    s = np.zeros((H, W), np.float32)
    a, tot = 1.0, 0.0
    for o in range(octaves):
        s += a * vnoise(H, W, scale / 2 ** o, rng)
        tot += a
        a *= 0.5
    return s / tot


def palette(stops, x):
    pos = np.array([p for p, _ in stops], np.float32)
    cols = np.array([c for _, c in stops], np.float32)
    return np.stack([np.interp(x, pos, cols[:, c]).astype(np.float32) for c in range(3)], -1)


def hue_shift_stops(stops, dh, sat_mul=1.0):
    out = []
    for p, c in stops:
        h, s, v = colorsys.rgb_to_hsv(*c)
        r, g, b = colorsys.hsv_to_rgb((h + dh) % 1.0, min(1, s * sat_mul), v)
        out.append((p, (r, g, b)))
    return out


def hex_edge(H, W, s, ox=0.0, oy=0.0):
    """returns 0 at hex centre -> 1 at hex edge (flat-top tiling), cell size s px"""
    y, x = np.mgrid[0:H, 0:W].astype(np.float32)
    x = x + ox
    y = y + oy
    rx, ry = 1.0 * s, 1.7320508 * s
    ax = np.mod(x, rx) - rx / 2
    ay = np.mod(y, ry) - ry / 2
    bx = np.mod(x - rx / 2, rx) - rx / 2
    by = np.mod(y - ry / 2, ry) - ry / 2
    use_a = (ax * ax + ay * ay) < (bx * bx + by * by)
    gx = np.abs(np.where(use_a, ax, bx))
    gy = np.abs(np.where(use_a, ay, by))
    h = np.maximum(gx * 0.5 + gy * 0.8660254, gx)
    return np.clip(h / (0.5 * s), 0, 1)


PAL_A = [
    (0.00, (0.10, 0.02, 0.50)),
    (0.18, (0.08, 0.20, 1.00)),
    (0.36, (0.00, 0.75, 1.00)),
    (0.52, (0.05, 1.00, 0.55)),
    (0.66, (0.75, 1.00, 0.05)),
    (0.78, (1.00, 0.55, 0.02)),
    (0.90, (1.00, 0.05, 0.45)),
    (1.00, (0.70, 0.05, 1.00)),
]
PAL_B = hue_shift_stops(PAL_A, 0.40, 1.0)

CORE_PAL = [(0.0, (0.3, 1.6, 3.0)), (0.5, (1.8, 1.8, 2.4)), (1.0, (2.6, 0.4, 2.2))]

METAL = np.array([0.10, 0.105, 0.125], np.float32)


def make_wing(kind, seed):
    rng = np.random.default_rng(seed)
    if kind == 'fore':
        Wt, Ht = 2048, 1536
        x0, x1, z0, z1 = -0.06, 1.14, -0.22, 0.68
        outline = [(0.015, 0.05), (0.20, 0.22), (0.45, 0.38), (0.72, 0.52), (0.97, 0.61), (1.08, 0.56),
                   (1.09, 0.42), (1.02, 0.24), (0.92, 0.09), (0.74, -0.04), (0.52, -0.12), (0.29, -0.155),
                   (0.11, -0.11), (0.02, -0.045)]
        eyes = [((0.80, 0.36), 0.075, 'magenta')]
        apex = (1.00, 0.50)
    else:
        Wt, Ht = 1536, 2048
        x0, x1, z0, z1 = -0.06, 0.84, -1.16, 0.04
        outline = [(0.03, 0.005), (0.25, -0.02), (0.50, -0.06), (0.68, -0.14), (0.785, -0.28), (0.785, -0.44),
                   (0.71, -0.58), (0.61, -0.68), (0.555, -0.78), (0.525, -0.96), (0.475, -1.11), (0.425, -1.09),
                   (0.42, -0.91), (0.36, -0.79), (0.24, -0.67), (0.12, -0.51), (0.05, -0.32), (0.015, -0.12)]
        eyes = [((0.47, -0.37), 0.13, 'cyan'), ((0.58, -0.64), 0.048, 'gold')]
        apex = None
    sx = Wt / (x1 - x0)

    def to_px(p):
        p = np.asarray(p, float)
        return np.stack([(p[..., 0] - x0) * sx - 0.5, (z1 - p[..., 1]) * sx - 0.5], -1)

    def px_r(r):
        return r * sx

    ol = cr_closed(outline, 80)
    olp = to_px(ol)
    m8 = np.zeros((Ht, Wt), np.uint8)
    cv2.fillPoly(m8, [np.round(olp * 16).astype(np.int32)], 255, cv2.LINE_AA, shift=4)
    mask = m8.astype(np.float32) / 255
    inside = (m8 > 127).astype(np.uint8)
    d_edge = cv2.distanceTransform(inside, cv2.DIST_L2, 5)

    yy, xx = np.mgrid[0:Ht, 0:Wt].astype(np.float32)
    hpx = to_px((0.0, 0.0))
    d_h = np.sqrt((xx - hpx[0]) ** 2 + (yy - hpx[1]) ** 2)
    rr = d_h / (d_h + d_edge + 1e-3)

    # ------- veins --------------------------------------------------------
    vein8 = np.zeros((Ht, Wt), np.uint8)
    core8 = np.zeros((Ht, Wt), np.uint8)
    # choose vein targets along the outer margin by angle
    ang_ol = np.arctan2(ol[:, 1], ol[:, 0])
    dist_ol = np.hypot(ol[:, 0], ol[:, 1])
    if kind == 'fore':
        angs = np.linspace(math.radians(30), math.radians(-24), 10)
    else:
        angs = np.linspace(math.radians(-6), math.radians(-78), 10)
    veins = []
    for i, a in enumerate(angs):
        cand = np.where(np.abs(ang_ol - a) < 0.05)[0]
        if len(cand) == 0:
            cand = [np.argmin(np.abs(ang_ol - a))]
        j = cand[np.argmax(dist_ol[cand])]
        end = ol[j] * 0.995
        base = np.array([0.035 * math.cos(a), 0.035 * math.sin(a)])
        mid = (base + end) / 2
        perp = np.array([-(end - base)[1], (end - base)[0]])
        perp /= np.linalg.norm(perp) + 1e-9
        ctrl = mid + perp * (0.05 * math.sin(i * 1.7) + (0.03 if kind == 'fore' else -0.03))
        u = np.linspace(0, 1, 120)[:, None]
        pts = (1 - u) ** 2 * base + 2 * (1 - u) * u * ctrl + u ** 2 * end
        veins.append(pts)
        pp = to_px(pts)
        for k in range(len(pp) - 1):
            th = int(round(15 - 9 * u[k, 0]))
            cv2.line(vein8, tuple(np.round(pp[k] * 16).astype(int)), tuple(np.round(pp[k + 1] * 16).astype(int)),
                     255, th, cv2.LINE_AA, shift=4)
            cv2.line(core8, tuple(np.round(pp[k] * 16).astype(int)), tuple(np.round(pp[k + 1] * 16).astype(int)),
                     255, 3 if u[k, 0] < 0.8 else 2, cv2.LINE_AA, shift=4)
    # cross veins
    for frac in ([0.40, 0.70] if kind == 'fore' else [0.36, 0.66]):
        arc = []
        for i, v in enumerate(veins):
            f = frac + 0.04 * math.sin(i * 2.3 + frac * 9)
            arc.append(v[int(f * (len(v) - 1))])
        arc = np.array(arc)
        pp = to_px(arc)
        for k in range(len(pp) - 1):
            mid = (pp[k] + pp[k + 1]) / 2 + rng.normal(0, 6, 2)
            seg = np.array([pp[k], mid, pp[k + 1]])
            cv2.polylines(vein8, [np.round(seg * 16).astype(np.int32)], False, 255, 8, cv2.LINE_AA, shift=4)
            cv2.polylines(core8, [np.round(seg * 16).astype(np.int32)], False, 255, 2, cv2.LINE_AA, shift=4)
    vein = (vein8.astype(np.float32) / 255) * mask
    core = (core8.astype(np.float32) / 255) * mask

    # ------- voronoi panel cells ---------------------------------------
    seeds = np.full((Ht, Wt), 255, np.uint8)
    n_seeds = 110 if kind == 'fore' else 100
    pts_in = []
    tries = 0
    while len(pts_in) < n_seeds and tries < 20000:
        tries += 1
        p = (rng.random() * Wt, rng.random() * Ht)
        if inside[int(p[1]), int(p[0])] == 0:
            continue
        if any((p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2 < 70 ** 2 for q in pts_in):
            continue
        pts_in.append(p)
    for p in pts_in:
        seeds[int(p[1]), int(p[0])] = 0
    _, labels = cv2.distanceTransformWithLabels(seeds, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    edge = np.zeros_like(inside)
    edge[:, 1:] |= (labels[:, 1:] != labels[:, :-1]).astype(np.uint8)
    edge[1:, :] |= (labels[1:, :] != labels[:-1, :]).astype(np.uint8)
    d_seam = cv2.distanceTransform((1 - edge).astype(np.uint8), cv2.DIST_L2, 5)
    seam = np.exp(-(d_seam / 1.6) ** 2) * mask
    cell_edge_glow = np.exp(-(d_seam / 9.0)) * mask
    nl = labels.max() + 1
    cell_b = rng.uniform(0.78, 1.18, nl).astype(np.float32)
    cell_h = rng.uniform(-0.05, 0.05, nl).astype(np.float32)
    cell_glass = (rng.random(nl) < 0.16).astype(np.float32)
    cell_ph = rng.uniform(0, 1.2, nl).astype(np.float32)
    cb = cell_b[labels]
    ch = cell_h[labels]
    cg = cell_glass[labels] * (1 - smoothstep(0.0, 0.25, -rr + 0.25))
    cph = cell_ph[labels]

    # ------- membrane colours -------------------------------------------
    nz = fbm2(Ht, Wt, 260, rng, 5)
    nz2 = fbm2(Ht, Wt, 90, rng, 4)
    rn = np.clip(rr ** 1.7 + 0.10 * (nz - 0.5) + ch, 0, 1)
    colA = palette(PAL_A, rn)
    colB = palette(PAL_B, rn)
    hx = hex_edge(Ht, Wt, 13.0)
    hexmod = 0.80 + 0.20 * (1 - hx ** 3) + 0.06 * (nz2 - 0.5)
    shade = (cb * hexmod * (1 - 0.55 * seam))[..., None]
    # glassy cells: brighter, more transparent
    glass_boost = (1 + 0.35 * cg)[..., None]
    colA = colA * shade * glass_boost * 0.85
    colB = colB * shade * glass_boost * 0.85
    alpha = np.full((Ht, Wt), 0.86, np.float32) * (1 - 0.40 * cg)
    metal = np.zeros((Ht, Wt), np.float32)
    emis = np.zeros((Ht, Wt, 3), np.float32)
    # glowing cell borders of glass cells and faint panel seams
    edge_col = palette(PAL_B, np.clip(rn + 0.15, 0, 1))
    emis += edge_col * (cell_edge_glow * cg * 0.9)[..., None]
    emis += palette(PAL_B, rn) * (seam * 0.25)[..., None]

    # ------- circuit traces ---------------------------------------------
    tr8 = np.zeros((Ht, Wt), np.uint8)
    pad8 = np.zeros((Ht, Wt), np.uint8)
    n_tr = 170 if kind == 'fore' else 150
    dirs8 = [(math.cos(k * math.pi / 4), math.sin(k * math.pi / 4)) for k in range(8)]
    for _ in range(n_tr):
        for _t in range(50):
            p = np.array([rng.random() * Wt, rng.random() * Ht])
            if d_edge[int(p[1]), int(p[0])] > 40 and rr[int(p[1]), int(p[0])] > 0.18:
                break
        d = rng.integers(8)
        pts = [p.copy()]
        for s in range(rng.integers(2, 6)):
            L = rng.uniform(18, 70)
            p = p + np.array(dirs8[d]) * L
            if not (0 < p[0] < Wt - 1 and 0 < p[1] < Ht - 1) or d_edge[int(p[1]), int(p[0])] < 25:
                break
            pts.append(p.copy())
            d = (d + rng.choice([-1, 1])) % 8
        if len(pts) < 2:
            continue
        P = np.round(np.array(pts) * 16).astype(np.int32)
        cv2.polylines(tr8, [P], False, 255, 2, cv2.LINE_AA, shift=4)
        cv2.circle(pad8, tuple(P[-1]), 4 * 16, 255, -1, cv2.LINE_AA, shift=4)
        cv2.circle(pad8, tuple(P[0]), 3 * 16, 255, -1, cv2.LINE_AA, shift=4)
    tr = (np.maximum(tr8, pad8).astype(np.float32) / 255) * mask * (1 - vein)
    tr_col = palette([(0, (0.1, 1.6, 2.4)), (0.5, (2.0, 1.2, 0.1)), (1, (2.2, 0.1, 1.6))], rn)
    emis += tr_col * (tr * 0.6)[..., None]
    colA = colA * (1 - 0.3 * tr)[..., None]
    colB = colB * (1 - 0.3 * tr)[..., None]

    # ------- hinge plate (mechanical joint) -----------------------------
    rpl = px_r(0.11)
    plate = smoothstep(rpl + 2, rpl - 2, d_h) * mask
    rivets8 = np.zeros((Ht, Wt), np.uint8)
    for k in range(9):
        a = (angs[0] + 0.15) + (angs[-1] - angs[0] - 0.3) * k / 8
        c = to_px((0.075 * math.cos(a), 0.075 * math.sin(a)))
        cv2.circle(rivets8, tuple(np.round(c * 16).astype(int)), 9 * 16, 255, -1, cv2.LINE_AA, shift=4)
    rivets = rivets8.astype(np.float32) / 255 * plate
    plate_arc = np.exp(-((d_h - rpl + 10) / 3.0) ** 2) * mask
    plate_ring2 = np.exp(-((d_h - px_r(0.045)) / 2.5) ** 2) * mask

    # ------- apex dark band with LED spots (fore) ------------------------
    if apex is not None:
        ap = to_px(apex)
        d_ap = np.sqrt((xx - ap[0]) ** 2 + (yy - ap[1]) ** 2)
        band = smoothstep(px_r(0.26), px_r(0.22), d_ap) * mask
        band = np.maximum(band, smoothstep(34, 26, d_edge) * mask * smoothstep(0.55, 0.7, rr))
        dark = np.array([0.012, 0.010, 0.03], np.float32)
        colA = colA * (1 - band[..., None]) + dark * band[..., None]
        colB = colB * (1 - band[..., None]) + dark * band[..., None]
        metal = np.maximum(metal, band * 0.55)
        alpha = np.maximum(alpha, band * 0.97)
        spots8 = np.zeros((Ht, Wt), np.uint8)
        spot_c = [(0.97, 0.53, 0.020), (0.90, 0.48, 0.016), (1.03, 0.44, 0.018), (0.94, 0.40, 0.013),
                  (1.04, 0.33, 0.012), (0.86, 0.55, 0.011), (1.00, 0.24, 0.010)]
        for (sxp, szp, srad) in spot_c:
            c = to_px((sxp, szp))
            cv2.circle(spots8, tuple(np.round(c * 16).astype(int)), int(px_r(srad) * 16), 255, -1, cv2.LINE_AA,
                       shift=4)
        spots = spots8.astype(np.float32) / 255 * mask
        emis += spots[..., None] * np.array([2.2, 2.8, 3.4], np.float32)
        colA = colA * (1 - spots[..., None]) + spots[..., None] * 0.9
        colB = colB * (1 - spots[..., None]) + spots[..., None] * 0.9

    # ------- margin: metal rim, neon line, LED dots ----------------------
    rim = smoothstep(9, 6, d_edge) * mask
    neon = np.exp(-((d_edge - 13) / 2.0) ** 2) * mask
    neon_col = palette([(0, (0.2, 1.5, 3.0)), (0.5, (2.6, 0.4, 2.4)), (1.0, (3.0, 1.6, 0.3))],
                       np.mod(xx / Wt * 0.7 + yy / Ht * 0.5, 1.0))
    emis += neon_col * (neon * 1.4)[..., None]
    # LED dots
    seg = np.diff(olp, axis=0, append=olp[:1])
    arcl = np.concatenate([[0], np.cumsum(np.hypot(seg[:, 0], seg[:, 1]))[:-1]])
    total = arcl[-1]
    led8 = np.zeros((Ht, Wt), np.uint8)
    ledc = np.zeros((Ht, Wt, 3), np.float32)
    led_cols = [np.array(c, np.float32) for c in [(3.0, 3.0, 3.4), (0.4, 2.6, 3.6), (3.4, 0.6, 2.8)]]
    for k, s in enumerate(np.arange(0, total, 46.0)):
        j = np.searchsorted(arcl, s)
        p = ol[min(j, len(ol) - 1)]
        if np.hypot(*p) < 0.2:
            continue
        cpx = olp[min(j, len(ol) - 1)]
        # move inward along the distance gradient
        ix, iy = int(np.clip(cpx[0], 1, Wt - 2)), int(np.clip(cpx[1], 1, Ht - 2))
        q = cpx.copy()
        for _ in range(30):
            ix, iy = int(np.clip(q[0], 1, Wt - 2)), int(np.clip(q[1], 1, Ht - 2))
            if d_edge[iy, ix] >= 24:
                break
            gxd = d_edge[iy, ix + 1] - d_edge[iy, ix - 1]
            gyd = d_edge[iy + 1, ix] - d_edge[iy - 1, ix]
            n = math.hypot(gxd, gyd) + 1e-6
            q = q + np.array([gxd, gyd]) / n * 1.5
        tmp = np.zeros((Ht, Wt), np.uint8)
        cv2.circle(led8, tuple(np.round(q * 16).astype(int)), 5 * 16, 255, -1, cv2.LINE_AA, shift=4)
        c = led_cols[k % 3]
        cv2.circle(ledc, tuple(np.round(q * 16).astype(int)), 5 * 16, tuple(float(v) for v in c), -1, cv2.LINE_AA,
                   shift=4)
    led = led8.astype(np.float32) / 255 * mask
    emis += ledc * mask[..., None] * 1.3

    # ------- eyespots -----------------------------------------------------
    eye_cols = {'magenta': ((3.2, 0.5, 2.6), (1.0, 0.45, 0.05), (1.0, 0.05, 0.5)),
                'cyan': ((0.4, 2.8, 3.6), (1.0, 0.75, 0.05), (0.9, 0.05, 0.6)),
                'gold': ((3.4, 2.0, 0.4), (1.0, 0.25, 0.6), (0.3, 0.2, 1.0))}
    eye_mask = np.zeros((Ht, Wt), np.float32)
    for (ec, erad, ename) in eyes:
        c = to_px(ec)
        R = px_r(erad)
        d = np.sqrt((xx - c[0]) ** 2 + (yy - c[1]) ** 2) / R
        th = np.arctan2(yy - c[1], xx - c[0])
        ring_c, iris1, iris2 = [np.array(v, np.float32) for v in eye_cols[ename]]
        disk = smoothstep(1.0 + 1.5 / R, 1.0 - 1.5 / R, d)
        bezel = disk * smoothstep(0.86, 0.88, d)
        ticks = (np.cos(th * 36) > 0.6) * np.exp(-((d - 0.93) / 0.02) ** 2)
        neonr = np.exp(-((d - 0.83) / 0.025) ** 2)
        iris = smoothstep(0.80, 0.78, d) * smoothstep(0.43, 0.45, d)
        streak = 0.6 + 0.4 * np.cos(th * 28 + 3 * np.sin(th * 5)) * smoothstep(0.45, 0.8, d)
        iris_col = (iris1[None, None, :] * (1 - smoothstep(0.45, 0.8, d))[..., None]
                    + iris2[None, None, :] * smoothstep(0.45, 0.8, d)[..., None])
        inner_ring = np.exp(-((d - 0.43) / 0.012) ** 2)
        pupil = smoothstep(0.42, 0.40, d)
        hl = np.exp(-(((xx - c[0] + 0.16 * R) ** 2 + (yy - c[1] + 0.18 * R) ** 2) / (0.07 * R) ** 2))
        lens_grad = (0.02 + 0.10 * (1 - d / 0.42).clip(0, 1) ** 2)
        e_col = (bezel[..., None] * METAL * 0.8
                 + iris[..., None] * iris_col * streak[..., None] * 0.9
                 + pupil[..., None] * np.array([0.01, 0.015, 0.05], np.float32))
        e_em = (ticks[..., None] * ring_c * 0.8 + neonr[..., None] * ring_c * 1.6
                + iris[..., None] * iris_col * streak[..., None] * 1.2
                + inner_ring[..., None] * np.array([3.0, 3.0, 3.0], np.float32)
                + pupil[..., None] * (lens_grad[..., None] * ring_c * 0.6)
                + hl[..., None] * np.array([4.0, 4.0, 4.5], np.float32))
        w = disk[..., None]
        colA = colA * (1 - w) + e_col * w
        colB = colB * (1 - w) + e_col * w
        emis = emis * (1 - w) + e_em * w
        metal = np.maximum(metal, bezel * 1.0 + pupil * 0.6)
        alpha = np.maximum(alpha, disk)
        eye_mask = np.maximum(eye_mask, disk)

    # ------- veins, plate, rim as metal ---------------------------------
    hard = np.clip(np.maximum.reduce([vein, rim, plate]), 0, 1) * (1 - eye_mask)
    metal_col = METAL * (1 + 0.25 * (nz2 - 0.5))[..., None]
    colA = colA * (1 - hard[..., None]) + metal_col * hard[..., None]
    colB = colB * (1 - hard[..., None]) + metal_col * hard[..., None]
    metal = np.maximum(metal, hard)
    alpha = np.maximum(alpha, hard)
    # rivets bright metal, plate glow lines
    colA += rivets[..., None] * 0.25
    colB += rivets[..., None] * 0.25
    emis += plate_arc[..., None] * np.array([0.5, 2.4, 3.2], np.float32) * 1.2
    emis += plate_ring2[..., None] * np.array([3.0, 0.6, 2.6], np.float32)
    emis = emis * (1 - plate[..., None] * 0.8) + plate_arc[..., None] * 0
    core_col = palette(CORE_PAL, rr)
    emis += core_col * (core * (1 - eye_mask) * (1 - plate * 0.7) * 1.0)[..., None]
    # metal LED bezels
    metal = np.maximum(metal, led * 0.6)
    alpha = np.maximum(alpha, led)

    alpha = np.clip(alpha, 0, 1) * mask
    phase = (2 * np.pi * (1.5 * rr + 0.8 * nz) + cph).astype(np.float32)

    T1 = np.concatenate([colA * alpha[..., None], alpha[..., None]], -1).astype(np.float32)
    T2 = np.concatenate([colB * alpha[..., None], (metal * alpha)[..., None]], -1).astype(np.float32)
    T3 = np.concatenate([emis * mask[..., None], (phase * alpha)[..., None]], -1).astype(np.float32)
    # margin points (for sparkle emitters), in plane coords
    margin = ol[np.hypot(ol[:, 0], ol[:, 1]) > 0.55]
    return dict(T1=T1, T2=T2, T3=T3, ext=np.array([x0, x1, z0, z1], np.float32), margin=margin.astype(np.float32))


if __name__ == '__main__':
    res = {}
    for kind, seed in (('fore', 3), ('hind', 5)):
        w = make_wing(kind, seed)
        for k, v in w.items():
            res[f'{kind}_{k}'] = v
        # preview: composite over dark bg with emission
        a = w['T1'][..., 3:4]
        prev = w['T1'][..., :3] + w['T3'][..., :3] * 0.6 + (1 - a) * 0.02
        prev = prev / (1 + prev)
        cv2.imwrite(os.path.join(OUT, f'prev_{kind}.jpg'),
                    (np.clip(prev, 0, 1) ** (1 / 2.2) * 255)[..., ::-1].astype(np.uint8))
        prevB = w['T2'][..., :3] + w['T3'][..., :3] * 0.6 + (1 - a) * 0.02
        prevB = prevB / (1 + prevB)
        cv2.imwrite(os.path.join(OUT, f'prevB_{kind}.jpg'),
                    (np.clip(prevB, 0, 1) ** (1 / 2.2) * 255)[..., ::-1].astype(np.uint8))
    np.savez(os.path.join(OUT, 'wings.npz'), **res)
    print('ok')
