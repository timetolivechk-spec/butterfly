"""Robotic alien butterfly — software renderer (numpy + OpenCV).
usage:
  python3 render.py still t1 [t2 ...]          -> stills/still_<t>.jpg
  python3 render.py chunk i0 i1 out.mp4        -> frames [i0,i1) encoded with x264
"""
import numpy as np, cv2, math, os, sys, subprocess, time

cv2.setNumThreads(1)
HERE = os.path.dirname(os.path.abspath(__file__))
W, H = int(os.environ.get('RW', 1920)), int(os.environ.get('RH', 1080))
SS = int(os.environ.get('SS', 2))
FPS = 30
DUR = float(os.environ.get('DUR', 30.0))
f32 = np.float32
STRIP = 256
FOVS = float(os.environ.get('FOVS', 1.0))

# ----------------------------------------------------------------------------- assets
E = np.load(os.path.join(HERE, 'assets', 'env.npz'))
NEB = E['neb'] * 0.85
NEB_H, NEB_W = NEB.shape[:2]
NEB_S = cv2.GaussianBlur(cv2.resize(NEB, (512, 256), interpolation=cv2.INTER_AREA), (0, 0), 2.0)
NEB_D = cv2.GaussianBlur(cv2.resize(NEB, (64, 32), interpolation=cv2.INTER_AREA), (0, 0), 3.0)
S_DIR = E['S_DIR'].astype(f32)
P_DIR = E['P_DIR'].astype(f32)
M_DIR = E['M_DIR'].astype(f32)
SV, SB, SC, STW = E['sv'], E['sb'], E['sc'], E['stw']
PTEX, RA, RC, MTEX = E['ptex'], E['ra'], E['rc'], E['mtex']

STAR_COL = np.array([0.85, 0.95, 1.0], f32) * 2.0
FILL_DIR = (np.array([-0.6, -0.55, -0.45]) / np.linalg.norm([-0.6, -0.55, -0.45])).astype(f32)
FILL_COL = np.array([0.9, 0.12, 0.75], f32) * 0.55
RIM_DIR = (np.array([0.7, 0.35, -0.6]) / np.linalg.norm([0.7, 0.35, -0.6])).astype(f32)
RIM_COL = np.array([0.1, 0.55, 1.0], f32) * 0.5

WG = np.load(os.path.join(HERE, 'assets', 'wings.npz'))
WT = {}
for kind in ('fore', 'hind'):
    lv = []
    t1, t2, t3 = WG[kind + '_T1'], WG[kind + '_T2'], WG[kind + '_T3']
    for L in range(4):
        lv.append((t1, t2, t3))
        t1, t2, t3 = [cv2.resize(x, (x.shape[1] // 2, x.shape[0] // 2), interpolation=cv2.INTER_AREA) for x in
                      (t1, t2, t3)]
    a = WG[kind + '_T1'][..., 3]
    rows = np.where(a.max(1) > 0.002)[0]
    cols = np.where(a.max(0) > 0.002)[0]
    x0, x1, z0, z1 = [float(v) for v in WG[kind + '_ext']]
    Ht_, Wt_ = a.shape
    sx = Wt_ / (x1 - x0)
    tight = (x0 + cols[0] / sx, x0 + (cols[-1] + 1) / sx, z1 - (rows[-1] + 1) / sx, z1 - rows[0] / sx)
    WT[kind] = dict(lv=lv, ext=(x0, x1, z0, z1), size=(Wt_, Ht_), tight=tight, margin=WG[kind + '_margin'])


# ----------------------------------------------------------------------------- math helpers
def nrm(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def smoothstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def Rx(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def Ry(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def Rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def cospal(x, a=(0.5, 0.5, 0.5), b=(0.5, 0.5, 0.5), c=(1, 1, 1), d=(0.0, 0.33, 0.67)):
    x = np.asarray(x, f32)[..., None]
    return (np.array(a, f32) + np.array(b, f32) * np.cos(2 * np.pi * (np.array(c, f32) * x + np.array(d, f32)))).astype(f32)


def env_sample(dw, img):
    """bilinear lookup of equirect img for world directions dw (n,3)"""
    hh, ww = img.shape[:2]
    lon = np.arctan2(dw[:, 0], dw[:, 2])
    lat = np.arcsin(np.clip(dw[:, 1], -1, 1))
    x = (lon + np.pi) / (2 * np.pi) * ww - 0.5
    y = (np.pi / 2 - lat) / np.pi * hh - 0.5
    x0 = np.floor(x).astype(np.int64)
    y0 = np.floor(y).astype(np.int64)
    fx = (x - x0)[:, None].astype(f32)
    fy = (y - y0)[:, None].astype(f32)
    xa, xb = x0 % ww, (x0 + 1) % ww
    ya, yb = np.clip(y0, 0, hh - 1), np.clip(y0 + 1, 0, hh - 1)
    return ((img[ya, xa] * (1 - fx) + img[ya, xb] * fx) * (1 - fy) + (img[yb, xa] * (1 - fx) + img[yb, xb] * fx) * fy)


def hexd(x, y):
    rx, ry = 1.0, 1.7320508
    ax = np.mod(x, rx) - 0.5
    ay = np.mod(y, ry) - ry / 2
    bx = np.mod(x - 0.5, rx) - 0.5
    by = np.mod(y - ry / 2, ry) - ry / 2
    ua = ax * ax + ay * ay < bx * bx + by * by
    gx = np.abs(np.where(ua, ax, bx))
    gy = np.abs(np.where(ua, ay, by))
    return np.clip(np.maximum(gx * 0.5 + gy * 0.8660254, gx) / 0.5, 0, 1)


def hermite(keys, t):
    ts = np.array([k[0] for k in keys])
    vals = np.array([k[1:] for k in keys], float)
    n = len(ts)
    i = int(np.clip(np.searchsorted(ts, t) - 1, 0, n - 2))
    def tan(j):
        if j == 0:
            return (vals[1] - vals[0]) / (ts[1] - ts[0])
        if j == n - 1:
            return (vals[-1] - vals[-2]) / (ts[-1] - ts[-2])
        return (vals[j + 1] - vals[j - 1]) / (ts[j + 1] - ts[j - 1])
    h = ts[i + 1] - ts[i]
    s = np.clip((t - ts[i]) / h, 0, 1)
    h00, h10, h01, h11 = 2 * s ** 3 - 3 * s ** 2 + 1, s ** 3 - 2 * s ** 2 + s, -2 * s ** 3 + 3 * s ** 2, s ** 3 - s ** 2
    return h00 * vals[i] + h10 * h * tan(i) + h01 * vals[i + 1] + h11 * h * tan(i + 1)


# ----------------------------------------------------------------------------- animation
FLAP_F = 1.45
SPEED = 0.8


def flap(t):
    return math.radians(20 + 48 * math.sin(2 * math.pi * FLAP_F * t))


def heading(t):
    return 0.22 * (math.sin(0.19 * t + 0.5) - math.sin(0.5))


_TG = np.linspace(0, DUR + 3, int((DUR + 3) * 240) + 1)
_psi = np.array([heading(t) for t in _TG])
_dt = _TG[1] - _TG[0]
_PX = np.concatenate([[0], np.cumsum(SPEED * np.sin(_psi[:-1]) * _dt)])
_PZ = np.concatenate([[0], np.cumsum(SPEED * np.cos(_psi[:-1]) * _dt)])


def path(t):
    return np.array([np.interp(t, _TG, _PX), 0.30 * math.sin(0.27 * t), np.interp(t, _TG, _PZ)])


def bfly_state(t):
    Psm = path(t)
    psi = heading(t)
    ph = 2 * math.pi * FLAP_F * t
    bob = -0.05 * math.sin(ph - 0.5)
    pitch = math.radians(18 + 4 * math.sin(ph - 1.2))
    dpsi = (heading(t + 0.01) - heading(t - 0.01)) / 0.02
    roll = math.radians(5 * math.sin(0.43 * t + 1.0)) - dpsi * 1.5
    B = Ry(psi) @ Rx(-pitch) @ Rz(roll)
    return Psm + np.array([0, bob, 0]), B, Psm, psi


HINGE = {'fore': np.array([0.055, 0.045, 0.25]), 'hind': np.array([0.05, 0.02, 0.11])}
LAG = {'fore': 0.0, 'hind': 0.06}
AMP = {'fore': 1.0, 'hind': 0.93}
SWEEP = {'fore': math.radians(7), 'hind': math.radians(3)}
WINGS = [('hind', 1), ('hind', -1), ('fore', 1), ('fore', -1)]


def wing_local(kind, side, t):
    phi = flap(t - LAG[kind]) * AMP[kind]
    sig = SWEEP[kind] * math.sin(2 * math.pi * FLAP_F * t + math.pi / 2)
    a = np.array([side * math.cos(phi), math.sin(phi), 0.0])
    b = np.array([0.0, 0.0, 1.0])
    ex = math.cos(sig) * a + math.sin(sig) * b
    ez = -math.sin(sig) * a + math.cos(sig) * b
    h = HINGE[kind] * np.array([side, 1, 1])
    return h, ex, ez


def wing_point_world(kind, side, xz, t):
    P, B, _, _ = bfly_state(t)
    h, ex, ez = wing_local(kind, side, t)
    return P + B @ (h + xz[0] * ex + xz[1] * ez)


# camera keys: t, az, el, dist, fov, look_z, look_y
CAM_KEYS = [
    (0.0, 194, -1, 7.8, 52, 0.0, 0.30),
    (4.5, 214, 5, 5.8, 48, 0.0, 0.15),
    (8.5, 262, 7, 4.1, 45, 0.05, 0.05),
    (12.5, 318, 4, 2.8, 42, 0.20, 0.03),
    (16.0, 366, 6, 1.8, 38, 0.36, 0.02),
    (19.0, 410, 16, 2.4, 42, 0.22, 0.02),
    (22.5, 452, 46, 3.6, 46, 0.0, 0.0),
    (26.0, 506, 20, 5.2, 48, 0.0, 0.08),
    (30.0, 543, 1, 8.6, 54, 0.0, 0.30),
]


def camera(t):
    az, el, dist, fov, lz, ly = hermite(CAM_KEYS, t)
    az += 0.6 * math.sin(0.7 * t)
    el += 0.5 * math.sin(0.9 * t + 1)
    _, _, Psm, psi = bfly_state(t)
    Rh = Ry(psi)
    target = Psm + Rh @ np.array([0, ly, lz])
    azr, elr = math.radians(az), math.radians(el)
    o = Rh @ np.array([math.sin(azr) * math.cos(elr), math.sin(elr), math.cos(azr) * math.cos(elr)])
    C = target + dist * o
    fwd = nrm(target - C)
    right = nrm(np.cross([0, 1, 0], fwd))
    up = np.cross(fwd, right)
    roll = math.radians(3 * math.sin(0.31 * t + 0.4))
    r2 = math.cos(roll) * right + math.sin(roll) * up
    u2 = -math.sin(roll) * right + math.cos(roll) * up
    R = np.stack([r2, u2, fwd])
    f = (W / 2) / math.tan(math.radians(fov * FOVS) / 2)
    return C, R, f


# ----------------------------------------------------------------------------- background
_PXC = (np.arange(W, dtype=f32) + 0.5 - W / 2)
_PYC = (np.arange(H, dtype=f32) + 0.5 - H / 2)


def background(C, R, f, t):
    d = np.empty((H, W, 3), f32)
    d[..., 0] = (_PXC / f)[None, :]
    d[..., 1] = (-_PYC / f)[:, None]
    d[..., 2] = 1
    d /= np.linalg.norm(d, axis=-1, keepdims=True)
    dw = d @ R.astype(f32)
    del d
    lon = np.arctan2(dw[..., 0], dw[..., 2])
    lat = np.arcsin(np.clip(dw[..., 1], -1, 1))
    mx = ((lon + np.pi) / (2 * np.pi) * NEB_W - 0.5).astype(f32)
    my = ((np.pi / 2 - lat) / np.pi * NEB_H - 0.5).astype(f32)
    bg = cv2.remap(NEB, mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_WRAP)
    bg = np.maximum(bg, 0)
    # stars
    sc = SV @ R.T.astype(f32)
    vis = sc[:, 2] > 0.05
    sc = sc[vis]
    x = W / 2 + f * sc[:, 0] / sc[:, 2] - 0.5
    y = H / 2 - f * sc[:, 1] / sc[:, 2] - 0.5
    ok = (x > 0) & (x < W - 2) & (y > 0) & (y < H - 2)
    x, y = x[ok], y[ok]
    b = (SB[vis][ok] * (1 + 0.3 * np.sin(2.7 * t + STW[vis][ok])))[:, None] * SC[vis][ok] * 2.2
    ix, iy = np.floor(x).astype(np.int64), np.floor(y).astype(np.int64)
    fx, fy = (x - ix)[:, None], (y - iy)[:, None]
    acc = np.zeros((H * W, 3), f32)
    for ox, oy, w in ((0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)), (0, 1, (1 - fx) * fy), (1, 1, fx * fy)):
        idx = (iy + oy) * W + ix + ox
        for c in range(3):
            acc[:, c] += np.bincount(idx, weights=(w[:, 0] * b[:, c]), minlength=H * W).astype(f32)
    bg += acc.reshape(H, W, 3)
    draw_sun(bg, dw, R, f)
    draw_body(bg, dw, f, P_DIR, math.radians(6.5), PTEX, rings=True)
    draw_body(bg, dw, f, M_DIR, math.radians(1.7), MTEX, rings=False)
    return bg


def draw_sun(bg, dw, R, f):
    sc = R @ S_DIR
    if sc[2] < 0.05:
        return
    x = W / 2 + f * sc[0] / sc[2]
    y = H / 2 - f * sc[1] / sc[2]
    rpx = f * 0.0055
    if x < -200 or x > W + 200 or y < -200 or y > H + 200:
        return
    x0, x1 = int(max(0, x - rpx - 4)), int(min(W, x + rpx + 5))
    y0, y1 = int(max(0, y - rpx - 4)), int(min(H, y + rpx + 5))
    if x1 <= x0 or y1 <= y0:
        return
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(f32)
    d = np.sqrt((xx + 0.5 - x) ** 2 + (yy + 0.5 - y) ** 2) / rpx
    disc = np.clip((1 - d) * rpx + 0.5, 0, 1)
    limb = 0.6 + 0.4 * np.sqrt(np.clip(1 - d * d, 0, 1))
    bg[y0:y1, x0:x1] += (disc * limb)[..., None] * np.array([11, 14, 16], f32)


def draw_body(bg, dw, f, PD, angr, tex, rings):
    D = 1000.0
    Rp = D * math.sin(angr)
    bound = math.asin(min(0.999, math.sin(angr) * (3.2 if rings else 1.1)))
    cosb = dw @ PD
    m = cosb > math.cos(bound)
    if not m.any():
        return
    rows = np.where(m.any(1))[0]
    cols = np.where(m.any(0))[0]
    y0, y1, x0, x1 = rows[0], rows[-1] + 1, cols[0], cols[-1] + 1
    for ya in range(y0, y1, 320):
        _draw_body_strip(bg, dw, f, PD, angr, tex, rings, ya, min(y1, ya + 320), x0, x1)


def _draw_body_strip(bg, dw, f, PD, angr, tex, rings, y0, y1, x0, x1):
    D = 1000.0
    Rp = D * math.sin(angr)
    d = dw[y0:y1, x0:x1].astype(np.float64)
    c = PD.astype(np.float64) * D
    b = d @ c
    perp2 = D * D - b * b
    perp = np.sqrt(np.maximum(perp2, 0))
    pxw = D / f
    cov = np.clip((Rp - perp) / pxw + 0.5, 0, 1)
    hit = cov > 0
    tp = b - np.sqrt(np.maximum(Rp * Rp - perp2, 0))
    hp = d * tp[..., None] - c
    n = hp / Rp
    U = nrm(np.array([0.28, 1.0, 0.12]))
    E1 = nrm(np.cross(U, [0, 0, 1]))
    E2 = np.cross(E1, U)
    lat = np.arcsin(np.clip(n @ U, -1, 1))
    lon = np.arctan2(n @ E2, n @ E1)
    th, tw = tex.shape[:2]
    mx = ((lon + np.pi) / (2 * np.pi) * tw - 0.5).astype(f32)
    my = ((np.pi / 2 - lat) / np.pi * th - 0.5).astype(f32)
    alb = cv2.remap(tex, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
    SL = nrm(0.9 * S_DIR.astype(np.float64) - 0.85 * PD.astype(np.float64) + np.array([0.15, 0.35, 0.0]))
    ndl = n @ SL
    lam = np.clip(ndl, 0, 1) ** 0.8 * smoothstep(-0.05, 0.15, ndl)
    vdn = np.clip(-(n * d).sum(-1), 0, 1)
    rim = (1 - vdn) ** 3.5
    pcol = alb * (lam * 1.5 + 0.025)[..., None]
    if rings:
        pcol += rim[..., None] * np.array([0.25, 0.65, 1.1]) * (0.15 + 1.4 * np.clip(ndl + 0.25, 0, 1))[..., None]
    else:
        pcol += rim[..., None] * np.array([0.3, 0.4, 0.6]) * 0.4 * np.clip(ndl + 0.2, 0, 1)[..., None]
    reg = bg[y0:y1, x0:x1].astype(np.float64)
    out = reg * (1 - cov[..., None]) + pcol * cov[..., None]
    if rings:
        Nr = U
        dn = d @ Nr
        dn = np.where(np.abs(dn) < 1e-9, 1e-9, dn)
        tr = (c @ Nr) / dn
        hr = d * tr[..., None] - c
        rho = np.linalg.norm(hr, axis=-1) / Rp
        valid = (tr > 0) & (rho > 1.35) & (rho < 2.45)
        idx = np.clip(((rho - 1.35) / 1.1 * (len(RA) - 1)).astype(np.int64), 0, len(RA) - 1)
        ra = RA[idx] * valid
        rcol = RC[idx] * (0.12 + 0.55 * abs(float(Nr @ SL)))
        hs = hr - (hr @ SL)[..., None] * SL
        shadow = (np.linalg.norm(hs, axis=-1) < Rp) & ((hr @ SL) < 0)
        rcol = rcol * np.where(shadow, 0.06, 1.0)[..., None]
        front = ~hit | (tr < tp)
        ra = ra * np.where(front, 1.0, 1.0 - cov)
        out = out * (1 - ra[..., None]) + rcol * ra[..., None]
    bg[y0:y1, x0:x1] = out.astype(f32)


# ----------------------------------------------------------------------------- butterfly body
def bezier(p0, p1, p2, u):
    u = np.asarray(u)[:, None]
    return (1 - u) ** 2 * p0 + 2 * (1 - u) * u * p1 + u ** 2 * p2


def build_body(t):
    pr = []
    I = np.eye(3)
    pr.append(dict(c=[0, 0.02, 0.42], r=[0.07, 0.064, 0.068], m='head'))
    for s in (-1, 1):
        pr.append(dict(c=[s * 0.056, 0.035, 0.447], r=[0.05, 0.05, 0.05], m='eye', side=s))
    pr.append(dict(c=[0, 0.012, 0.34], r=[0.052, 0.052, 0.05], m='chrome'))
    pr.append(dict(c=[0, 0.0, 0.215], r=[0.094, 0.09, 0.15], m='thorax'))
    for i in range(8):
        u = i / 7
        z = 0.055 - i * 0.094
        y = -0.012 - 0.09 * u ** 2 + 0.015 * math.sin(t * 2.1 + i * 0.6) * u
        x = 0.012 * math.sin(t * 1.3 + i * 0.5) * u
        rad = 0.080 * (1 - u) + 0.028 * u
        pr.append(dict(c=[x, y, z], r=[rad, rad * 0.94, 0.069], m='seg', idx=i))
    # antennae
    for s in (-1, 1):
        sw = 0.025 * math.sin(t * 2.3 + (0 if s > 0 else 1.1))
        p0 = np.array([s * 0.03, 0.07, 0.47])
        p1 = np.array([s * 0.10, 0.31 + sw, 0.72])
        p2 = np.array([s * 0.25 + sw, 0.45, 0.98])
        us = np.linspace(0, 0.93, 44)
        pts = bezier(p0, p1, p2, us)
        for k, p in enumerate(pts):
            pr.append(dict(c=p, r=[0.0085 - 0.002 * us[k]] * 3, m='ant', k=k))
        tan_ = nrm(p2 - pts[-1] + 1e-9)
        for j, (off, rr) in enumerate(((0.0, 0.014), (0.022, 0.02), (0.044, 0.015))):
            pr.append(dict(c=pts[-1] + tan_ * (0.012 + off), r=[rr] * 3, m='club', j=j))
    # legs (folded)
    for s in (-1, 1):
        for li, zz in enumerate((0.30, 0.22, 0.14)):
            hip = np.array([s * 0.045, -0.07, zz])
            knee = np.array([s * 0.13, -0.15, zz + 0.05 - li * 0.03])
            foot = np.array([s * 0.12, -0.27, zz - 0.07 - li * 0.05])
            for a_, b_, rad, n in ((hip, knee, 0.011, 15), (knee, foot, 0.0075, 18)):
                for u in np.linspace(0, 1, n):
                    pr.append(dict(c=a_ * (1 - u) + b_ * u, r=[rad] * 3, m='leg'))
            pr.append(dict(c=knee, r=[0.014] * 3, m='joint'))
            pr.append(dict(c=foot, r=[0.009] * 3, m='joint'))
    # proboscis coil
    for k in range(0):
        a = k * 0.5
        rad = 0.022 * (1 - k / 30)
        p = np.array([0, -0.065 - rad * math.cos(a), 0.44 + rad * math.sin(a)])
        pr.append(dict(c=p, r=[0.0045] * 3, m='prob'))
    return pr


def shade_metal(N, V, hue0, F0s, refl, sp, R_cam, albedo=0.03):
    cosv = np.clip((N * V).sum(1), 0, 1)[:, None]
    Rv = 2 * cosv * N - V
    env = env_sample(Rv @ R_cam, NEB_S)
    tint = cospal(hue0 + 0.55 * cosv[:, 0], a=(0.55, 0.55, 0.6), b=(0.45, 0.45, 0.4))
    F0 = F0s * (0.30 + 0.70 * tint)
    F = F0 + (1 - F0) * (1 - cosv) ** 5
    col = env * F * refl
    amb = env_sample(N @ R_cam, NEB_D)
    col += amb * albedo * 4
    for Ld, Lc, pw in ((LCAM['star'], STAR_COL, sp), (LCAM['fill'], FILL_COL, sp * 0.5),
                       (LCAM['rim'], RIM_COL, sp * 0.5)):
        ndl = np.clip(N @ Ld, 0, 1)[:, None]
        Hh = nrm(V + Ld[None, :])
        spec = np.clip((N * Hh).sum(1), 0, 1)[:, None] ** pw
        col += Lc * (spec * F * (pw / 16.0) * (ndl > 0) + albedo * ndl)
    return col


LCAM = {}


def shade(prim, Pc, N, V, pl, t, R_cam):
    m = prim['m']
    if m == 'eye':
        s = prim['side']
        u = np.arctan2(pl[:, 0] * s, pl[:, 2]) * 7.5
        v = np.arcsin(np.clip(pl[:, 1], -1, 1)) * 7.5
        hx = hexd(u, v)
        facet = 1 - hx ** 4
        g = np.clip(0.5 + 0.5 * pl[:, 1] + 0.25 * pl[:, 2], 0, 1)
        g2 = np.clip(g + 0.15 * math.sin(t * 1.7), 0, 1)[:, None]
        ecol = np.array([0.05, 0.85, 1.0], f32) * g2 + np.array([0.75, 0.05, 1.0], f32) * (1 - g2)
        em = ecol * (0.15 + 1.2 * facet ** 2)[:, None] * (0.9 + 0.2 * math.sin(t * 3.0)) * 0.75
        em *= (1 - 0.85 * smoothstep(0.75, 0.95, hx))[:, None]
        cosv = np.clip((N * V).sum(1), 0, 1)[:, None]
        F = 0.04 + 0.96 * (1 - cosv) ** 5
        Rv = 2 * cosv * N - V
        col = em + env_sample(Rv @ R_cam, NEB_S) * F * 2.0
        Hh = nrm(V + LCAM['star'][None, :])
        col += STAR_COL * np.clip((N * Hh).sum(1), 0, 1)[:, None] ** 400 * 6
        return col
    if m == 'head':
        col = shade_metal(N, V, 0.62, 0.8, 1.3, 90, R_cam)
        grille = smoothstep(0.55, 0.7, pl[:, 2]) * smoothstep(-0.05, -0.35, pl[:, 1])
        col += (grille * (0.5 + 0.5 * np.cos(pl[:, 0] * 60)) ** 4)[:, None] * np.array([0.2, 0.9, 1.4], f32)
        oc = np.exp(-((pl[:, 0] ** 2 + (pl[:, 1] - 0.9) ** 2 + (pl[:, 2] - 0.3) ** 2) / 0.02))
        col += oc[:, None] * np.array([3.0, 0.8, 2.6], f32)
        return col
    if m == 'chrome':
        return shade_metal(N, V, 0.70, 0.85, 1.3, 120, R_cam)
    if m == 'thorax':
        col = shade_metal(N, V, 0.58, 0.8, 1.3, 100, R_cam)
        u = np.arctan2(pl[:, 0], pl[:, 1]) * 3.2
        v = pl[:, 2] * 4.0
        hx = hexd(u, v)
        seam = smoothstep(0.82, 0.95, hx)
        col = col * (1 - 0.6 * seam)[:, None] + seam[:, None] * np.array([0.2, 1.1, 1.6], f32) * 0.7
        dd = np.sqrt(pl[:, 0] ** 2 + (pl[:, 1] - 0.93) ** 2 + (pl[:, 2] - 0.12) ** 2)
        ring = np.exp(-((dd - 0.36) / 0.035) ** 2)
        core = smoothstep(0.24, 0.12, dd)
        pul = 1 + 0.45 * math.sin(t * 5.0)
        col += ring[:, None] * np.array([0.2, 1.6, 2.6], f32) * 1.2
        col = col * (1 - core[:, None]) + core[:, None] * np.array([2.2, 0.35, 2.0], f32) * pul
        col += (smoothstep(0.10, 0.0, dd))[:, None] * np.array([1.4, 1.2, 1.6], f32) * pul
        return col
    if m == 'seg':
        i = prim['idx']
        col = shade_metal(N, V, 0.55 + 0.05 * i, 0.8, 1.3, 100, R_cam)
        band = np.exp(-((pl[:, 2] - 0.40) / 0.06) ** 2)
        bc = np.array([3.0, 0.35, 2.4], f32) if i % 2 == 0 else np.array([0.35, 2.2, 3.2], f32)
        pul = 0.55 + 0.9 * max(0.0, math.sin(4.0 * t - i * 0.9)) ** 4
        col += band[:, None] * bc * pul
        led = np.exp(-((pl[:, 0] ** 2 + pl[:, 2] ** 2) / 0.012)) * smoothstep(0.7, 0.9, pl[:, 1])
        col += led[:, None] * np.array([2.8, 3.0, 3.4], f32)
        return col
    if m == 'ant':
        col = shade_metal(N, V, 0.6, 0.85, 1.2, 80, R_cam)
        if prim['k'] % 4 == 0:
            col += np.array([0.3, 1.2, 2.0], f32) * 0.8
        return col
    if m == 'club':
        cosv = np.clip((N * V).sum(1), 0, 1)[:, None]
        base = np.array([3.4, 0.6, 2.8], f32) if prim['j'] != 1 else np.array([2.0, 2.6, 3.6], f32)
        return base * (0.6 + 0.9 * cosv) * (1.1 + 0.4 * math.sin(t * 6 + prim['j']))
    if m == 'leg':
        return shade_metal(N, V, 0.65, 0.8, 1.1, 80, R_cam)
    if m == 'joint':
        return shade_metal(N, V, 0.65, 0.8, 1.0, 80, R_cam) + np.array([0.2, 0.9, 1.5], f32)
    if m == 'prob':
        return shade_metal(N, V, 0.12, 0.95, 1.4, 80, R_cam) * np.array([1.2, 0.9, 0.45], f32)
    return shade_metal(N, V, 0.6, 0.8, 1.2, 80, R_cam)


# ----------------------------------------------------------------------------- butterfly render
def render_butterfly(t, C, R, f):
    fr = f * SS
    WR, HR = W * SS, H * SS
    cxr, cyr = WR / 2, HR / 2
    P, B, _, _ = bfly_state(t)
    Mc = R @ B
    tc = R @ (P - C)
    LCAM['star'] = (R @ S_DIR).astype(f32)
    LCAM['fill'] = (R @ FILL_DIR).astype(f32)
    LCAM['rim'] = (R @ RIM_DIR).astype(f32)

    def proj(pc):
        return np.stack([cxr + fr * pc[..., 0] / pc[..., 2], cyr - fr * pc[..., 1] / pc[..., 2]], -1)

    bbs = []
    # ---------------- wings
    wings = []
    for kind, side in WINGS:
        h, ex, ez = wing_local(kind, side, t)
        o = Mc @ h + tc
        exc, ezc = Mc @ ex, Mc @ ez
        wt = WT[kind]
        x0, x1, z0, z1 = wt['ext']
        tx0, tx1, tz0, tz1 = wt['tight']
        cpl = np.array([[x0, z1], [x1, z1], [x1, z0], [x0, z0]])
        tpl = np.array([[tx0, tz1], [tx1, tz1], [tx1, tz0], [tx0, tz0]])
        cc = o[None, :] + cpl[:, :1] * exc[None, :] + cpl[:, 1:] * ezc[None, :]
        tcn = o[None, :] + tpl[:, :1] * exc[None, :] + tpl[:, 1:] * ezc[None, :]
        if cc[:, 2].min() < 0.05:
            continue
        sp = proj(cc)
        tsp = proj(tcn)
        d1, d2 = tsp[2] - tsp[0], tsp[3] - tsp[1]
        area = 0.5 * abs(d1[0] * d2[1] - d1[1] * d2[0])
        if area < 30:
            continue
        bx0, by0 = np.floor(tsp.min(0)).astype(int) - 2
        bx1, by1 = np.ceil(tsp.max(0)).astype(int) + 2
        bx0, by0, bx1, by1 = max(bx0, 0), max(by0, 0), min(bx1, WR), min(by1, HR)
        if bx1 <= bx0 or by1 <= by0:
            continue
        Wt_, Ht_ = wt['size']
        tex_area = (tx1 - tx0) * (tz1 - tz0) * (Wt_ / (x1 - x0)) ** 2
        s = math.sqrt(area / tex_area)
        L = int(np.clip(math.floor(math.log2(max(1e-6, 1 / s)) + 0.25), 0, 3))
        Wl, Hl = Wt_ >> L, Ht_ >> L
        src = np.array([[0, 0], [Wl, 0], [Wl, Hl], [0, Hl]], f32) - 0.5
        Hcv = cv2.getPerspectiveTransform(src, (sp - 0.5).astype(f32))
        Hpl = cv2.getPerspectiveTransform(cpl.astype(f32), sp.astype(f32))
        Hinv = np.linalg.inv(Hpl)
        n = nrm(np.cross(exc, ezc))
        cen = o + (0.5 if kind == 'fore' else 0.4) * exc + (0.2 if kind == 'fore' else -0.4) * ezc
        V = -nrm(cen)
        ndv = float(n @ V)
        cos_t = abs(ndv)
        nf = n * (1 if ndv >= 0 else -1)
        Ls = LCAM['star']
        ndl = float(nf @ Ls)
        light = (np.array([0.08, 0.06, 0.12], f32) + 0.30
                 + STAR_COL * (0.30 * max(ndl, 0) + 0.36 * max(-ndl, 0))
                 + FILL_COL * max(float(nf @ LCAM['fill']), 0) * 0.5
                 + RIM_COL * max(float(nf @ LCAM['rim']), 0) * 0.5)
        Rv = 2 * cos_t * nf - V
        env = np.minimum(env_sample((Rv @ R)[None, :], NEB_S)[0], 0.9)
        F = 0.5 + 0.5 * (1 - cos_t) ** 5
        Hh = nrm(V + Ls)
        spec = max(float(nf @ Hh), 0) ** 300 * 3 * (ndl > 0)
        metal_col = (env * F * 1.6 + STAR_COL * spec).astype(f32)
        phi_ir = 5.0 * cos_t + 0.5 * t + (0 if kind == 'fore' else 1.1) + side * 0.3
        wings.append(dict(kind=kind, L=L, Hcv=Hcv, Hinv=Hinv, n=n, d=float(n @ o), bb=(bx0, by0, bx1, by1),
                          light=light.astype(f32), metal_col=metal_col, phi=phi_ir))
        bbs.append((bx0, by0, bx1, by1))

    # ---------------- body prims
    prims = []
    for p in build_body(t):
        c = Mc @ np.array(p['c'], float) + tc
        r = np.array(p['r'], float)
        rm = r.max()
        if c[2] - rm < 0.03:
            continue
        sx, sy = proj(c)
        rp = fr * rm / (c[2] - rm) + 2
        bx0, by0 = int(max(0, math.floor(sx - rp))), int(max(0, math.floor(sy - rp)))
        bx1, by1 = int(min(WR, math.ceil(sx + rp))), int(min(HR, math.ceil(sy + rp)))
        if bx1 <= bx0 or by1 <= by0:
            continue
        p['cc'] = c
        p['M'] = Mc.T  # camera -> local (prims are axis aligned in body frame)
        p['rr'] = r
        p['bb'] = (bx0, by0, bx1, by1)
        prims.append(p)
        bbs.append(p['bb'])
    if not bbs:
        return None
    bb = np.array(bbs)
    X0 = (bb[:, 0].min() // SS) * SS
    Y0 = (bb[:, 1].min() // SS) * SS
    X1 = min(WR, -(-bb[:, 2].max() // SS) * SS)
    Y1 = min(HR, -(-bb[:, 3].max() // SS) * SS)
    small = np.zeros(((Y1 - Y0) // SS, (X1 - X0) // SS, 4), f32)
    rp_wave = (t * 0.6 % 1.0) * 1.7 - 0.25
    glow = 0.85 + 0.15 * math.sin(2 * math.pi * 0.8 * t)
    for ys in range(Y0, Y1, STRIP):
        ye = min(Y1, ys + STRIP)
        hh, ww = ye - ys, X1 - X0
        layers = []
        Xs = np.arange(X0, X1, dtype=f32) + 0.5
        # wings
        for wd in wings:
            bx0, by0, bx1, by1 = wd['bb']
            xa, xb, ya, yb = max(bx0, X0), min(bx1, X1), max(by0, ys), min(by1, ye)
            if xb <= xa or yb <= ya:
                continue
            w_, h_ = xb - xa, yb - ya
            Tm = np.array([[1, 0, -xa], [0, 1, -ya], [0, 0, 1]], float)
            M = Tm @ wd['Hcv']
            tex = WT[wd['kind']]['lv'][wd['L']]
            t1 = cv2.warpPerspective(tex[0], M, (w_, h_), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
            a = t1[..., 3]
            if a.max() < 1e-3:
                continue
            t2 = cv2.warpPerspective(tex[1], M, (w_, h_), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
            t3 = cv2.warpPerspective(tex[2], M, (w_, h_), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
            X = np.arange(xa, xb, dtype=f32) + 0.5
            Y = np.arange(ya, yb, dtype=f32) + 0.5
            n = wd['n']
            den = (n[0] * (X - cxr) / fr)[None, :] - (n[1] * (Y - cyr) / fr)[:, None] + n[2]
            den = np.where(np.abs(den) < 1e-6, 1e-6, den)
            z = (wd['d'] / den).astype(f32)
            Hi = wd['Hinv']
            dn = Hi[2, 0] * X[None, :] + Hi[2, 1] * Y[:, None] + Hi[2, 2]
            pxp = (Hi[0, 0] * X[None, :] + Hi[0, 1] * Y[:, None] + Hi[0, 2]) / dn
            pzp = (Hi[1, 0] * X[None, :] + Hi[1, 1] * Y[:, None] + Hi[1, 2]) / dn
            r = np.sqrt(pxp * pxp + pzp * pzp)
            ph = t3[..., 3] / np.maximum(a, 1e-4)
            wm = (0.5 + 0.5 * np.sin(ph + wd['phi']))[..., None]
            alb = t1[..., :3] * (1 - wm) + t2[..., :3] * wm
            lm = alb.mean(-1, keepdims=True)
            alb = np.maximum(lm + (alb - lm) * 1.45, 0)
            pulse = (glow + 1.2 * np.exp(-((r - rp_wave) / 0.07) ** 2))[..., None]
            col = alb * wd['light'] + t2[..., 3:4] * wd['metal_col'] + t3[..., :3] * pulse * 0.7
            C_ = np.zeros((hh, ww, 3), f32)
            A_ = np.zeros((hh, ww), f32)
            Z_ = np.full((hh, ww), np.inf, f32)
            C_[ya - ys:yb - ys, xa - X0:xb - X0] = col
            A_[ya - ys:yb - ys, xa - X0:xb - X0] = a
            Z_[ya - ys:yb - ys, xa - X0:xb - X0] = np.where(a > 1e-4, z, np.inf)
            layers.append((C_, A_, Z_))
        # body
        zb = np.full((hh, ww), np.inf, f32)
        cb = np.zeros((hh, ww, 3), f32)
        anyb = False
        for p in prims:
            bx0, by0, bx1, by1 = p['bb']
            xa, xb, ya, yb = max(bx0, X0), min(bx1, X1), max(by0, ys), min(by1, ye)
            if xb <= xa or yb <= ya:
                continue
            X = np.arange(xa, xb, dtype=f32) + 0.5
            Y = np.arange(ya, yb, dtype=f32) + 0.5
            dxs = ((X - cxr) / fr)[None, :]
            dys = (-(Y - cyr) / fr)[:, None]
            M = p['M']
            rr = p['rr']
            o = (M @ (-p['cc'])) / rr
            dl = [(M[k, 0] * dxs + M[k, 1] * dys + M[k, 2]) / rr[k] for k in range(3)]
            a_ = dl[0] ** 2 + dl[1] ** 2 + dl[2] ** 2
            b_ = o[0] * dl[0] + o[1] * dl[1] + o[2] * dl[2]
            c_ = o @ o - 1
            disc = b_ * b_ - a_ * c_
            hitm = disc > 0
            if not hitm.any():
                continue
            tt = (-b_ - np.sqrt(np.maximum(disc, 0))) / a_
            zsub = zb[ya - ys:yb - ys, xa - X0:xb - X0]
            hitm &= (tt > 0.01) & (tt < zsub)
            if not hitm.any():
                continue
            iy, ix = np.nonzero(hitm)
            th = tt[iy, ix]
            dvec = np.stack([dxs[0, ix], dys[iy, 0], np.ones_like(th)], 1).astype(f32)
            pl = np.stack([o[k] + th * dl[k][iy, ix] for k in range(3)], 1)
            nl = pl / rr[None, :]
            Nc = nrm((nl @ M).astype(f32))   # local->camera = M.T ; row-vector form
            Vc = -nrm(dvec)
            Pc = dvec * th[:, None]
            col = shade(p, Pc, Nc, Vc, pl.astype(f32), t, R.astype(f32))
            zsub[iy, ix] = th
            csub = cb[ya - ys:yb - ys, xa - X0:xb - X0]
            csub[iy, ix] = col
            anyb = True
        if anyb:
            layers.append((cb, np.isfinite(zb).astype(f32), zb))
        if not layers:
            continue
        so = np.zeros((hh, ww, 4), f32)
        if len(layers) == 1:
            Cc, Aa, _ = layers[0]
            so[..., :3] = Cc
            so[..., 3] = Aa
            small[(ys - Y0) // SS:(ye - Y0) // SS] = cv2.resize(so, (ww // SS, hh // SS), interpolation=cv2.INTER_AREA)
            continue
        Cs = np.stack([l[0] for l in layers])
        As = np.stack([l[1] for l in layers])
        Zs = np.stack([l[2] for l in layers])
        Zs = np.where(np.isfinite(Zs), Zs, 1e9)
        order = np.argsort(-Zs, axis=0)
        Cs = np.take_along_axis(Cs, order[..., None], 0)
        As = np.take_along_axis(As, order, 0)
        oc = np.zeros((hh, ww, 3), f32)
        oa = np.zeros((hh, ww), f32)
        for k in range(len(layers)):
            ak = As[k]
            oc = Cs[k] + oc * (1 - ak)[..., None]
            oa = ak + oa * (1 - ak)
        so[..., :3] = oc
        so[..., 3] = oa
        small[(ys - Y0) // SS:(ye - Y0) // SS] = cv2.resize(so, (ww // SS, hh // SS), interpolation=cv2.INTER_AREA)
        del Cs, As, Zs, order, layers
    return (X0 // SS, Y0 // SS, small)


# ----------------------------------------------------------------------------- particles
_rng = np.random.default_rng(21)
NM = 2200
MOTES_P = np.stack([_rng.uniform(-9, 9, NM), _rng.uniform(-5, 5.5, NM), _rng.uniform(-10, 30, NM)], 1)
MOTES_V = _rng.normal(0, 0.03, (NM, 3))
MOTES_B = (0.25 + 1.6 * _rng.random(NM) ** 3).astype(f32)
_mc = np.array([(0.3, 0.9, 1.0), (1.0, 0.3, 0.85), (1.0, 0.75, 0.3), (0.6, 0.4, 1.0), (0.8, 0.95, 1.0)], f32)
MOTES_C = _mc[_rng.integers(0, len(_mc), NM)]
MOTES_R = _rng.uniform(0.006, 0.016, NM)
MOTES_PH = _rng.uniform(0, 6.28, NM)

# sparkle trail
_spawn = []
_r2 = np.random.default_rng(5)
_trail_cols = np.array([(0.4, 1.6, 2.2), (2.2, 0.5, 1.8), (2.2, 1.6, 0.4), (1.6, 1.6, 2.2)], f32)
for i in range(int((DUR + 1) * 160)):
    ts = i / 160 + _r2.uniform(0, 1 / 160) - 0.8
    side = 1 if _r2.random() < 0.5 else -1
    u = _r2.random()
    if u < 0.35:
        kind, pt = 'fore', np.array([1.0, 0.57])
    elif u < 0.6:
        kind, pt = 'hind', np.array([0.46, -1.07])
    else:
        kind = 'fore' if _r2.random() < 0.55 else 'hind'
        mg = WT[kind]['margin']
        pt = mg[_r2.integers(len(mg))]
    p0 = wing_point_world(kind, side, pt, max(ts, -0.8)) + _r2.normal(0, 0.035, 3)
    v = _r2.normal(0, 0.16, 3) + np.array([0, -0.05, 0])
    life = _r2.uniform(0.5, 1.6)
    _spawn.append((ts, *p0, *v, life, *_trail_cols[_r2.integers(4)], _r2.uniform(0.003, 0.008), _r2.uniform(0, 6.28)))
SPAWN = np.array(_spawn, np.float64)

_SPR = {}


def sprite(rq):
    if rq in _SPR:
        return _SPR[rq]
    r = rq / 4.0
    k = int(math.ceil(r + 2.5))
    yy, xx = np.mgrid[-k:k + 1, -k:k + 1].astype(f32)
    d = np.sqrt(xx * xx + yy * yy)
    if r < 1.6:
        s = np.exp(-(d / max(r, 0.6)) ** 2)
    else:
        disc = np.clip(r - d + 0.5, 0, 1)
        rim = np.exp(-((d - r + 0.8) / 0.9) ** 2) * 0.35
        s = disc * (0.75 + 0.25 * (d / r) ** 2) + rim * (d < r + 1)
    _SPR[rq] = (s.astype(f32), k)
    return _SPR[rq]


def draw_points(img, xs, ys, rads, cols):
    for x, y, r, c in zip(xs, ys, rads, cols):
        rq = int(np.clip(round(r * 4), 2, 480))
        s, k = sprite(rq)
        ix, iy = int(round(x - 0.5)), int(round(y - 0.5))
        x0, y0, x1, y1 = ix - k, iy - k, ix + k + 1, iy + k + 1
        sx0, sy0 = max(0, -x0), max(0, -y0)
        sx1, sy1 = s.shape[1] - max(0, x1 - W), s.shape[0] - max(0, y1 - H)
        if sx1 <= sx0 or sy1 <= sy0:
            continue
        img[max(0, y0):min(H, y1), max(0, x0):min(W, x1)] += s[sy0:sy1, sx0:sx1, None] * c[None, None, :]


def particles(C, R, f, t, zf):
    """returns (list_behind, list_front) of (xs, ys, rads, cols)"""
    A = 0.010
    res = []
    # motes
    P = MOTES_P + MOTES_V * t
    pc = (P - C) @ R.T
    z = pc[:, 2]
    ok = z > 0.25
    x = W / 2 + f * pc[:, 0] / np.maximum(z, 1e-3)
    y = H / 2 - f * pc[:, 1] / np.maximum(z, 1e-3)
    rint = f * MOTES_R / np.maximum(z, 1e-3)
    coc = A * f * np.abs(z - zf) / (np.maximum(z, 1e-3) * zf)
    rad = np.sqrt(rint ** 2 + coc ** 2 + 0.36)
    ok &= (x > -rad) & (x < W + rad) & (y > -rad) & (y < H + rad) & (rad < 160)
    tw = 0.75 + 0.25 * np.sin(3.1 * t + MOTES_PH)
    inten = MOTES_B * tw * np.clip((rint + 0.6) / rad, 0, 1) ** 1.5 * np.clip(1.4 / (0.3 + z * 0.12), 0, 1.4)
    col = MOTES_C * inten[:, None]
    res.append((x[ok], y[ok], rad[ok], col[ok], z[ok]))
    # trail
    S = SPAWN
    age = t - S[:, 0]
    alive = (age >= 0) & (age < S[:, 7])
    S, age = S[alive], age[alive]
    P = S[:, 1:4] + S[:, 4:7] * age[:, None]
    pc = (P - C) @ R.T
    z = pc[:, 2]
    ok = z > 0.2
    x = W / 2 + f * pc[:, 0] / np.maximum(z, 1e-3)
    y = H / 2 - f * pc[:, 1] / np.maximum(z, 1e-3)
    rint = f * S[:, 11] / np.maximum(z, 1e-3)
    coc = 0.45 * A * f * np.abs(z - zf) / (np.maximum(z, 1e-3) * zf)
    rad = np.sqrt(rint ** 2 + coc ** 2 + 0.36)
    fade = (1 - age / S[:, 7]) ** 1.4 * smoothstep(0, 0.08, age) * (0.65 + 0.35 * np.sin(22 * age + S[:, 12]))
    inten = fade * np.clip((rint + 0.6) / rad, 0, 1) ** 1.5
    col = S[:, 8:11] * inten[:, None]
    ok &= (x > -rad) & (x < W + rad) & (y > -rad) & (y < H + rad) & (rad < 160)
    res.append((x[ok], y[ok], rad[ok], col[ok], z[ok]))
    xs = np.concatenate([r[0] for r in res])
    ys = np.concatenate([r[1] for r in res])
    rs = np.concatenate([r[2] for r in res])
    cs = np.concatenate([r[3] for r in res]).astype(f32)
    zs = np.concatenate([r[4] for r in res])
    back = zs > zf
    return (xs[back], ys[back], rs[back], cs[back]), (xs[~back], ys[~back], rs[~back], cs[~back])


# ----------------------------------------------------------------------------- post
def radial_blur(img, cx, cy, n=48, density=0.92, decay=0.96):
    h, w = img.shape[:2]
    img = cv2.GaussianBlur(img, (0, 0), 1.5)
    acc = np.zeros_like(img)
    wsum = 0
    for i in range(n):
        s = 1 - density * i / n
        M = np.array([[s, 0, cx * (1 - s)], [0, s, cy * (1 - s)]], f32)
        wgt = decay ** i
        acc += cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                              borderMode=cv2.BORDER_CONSTANT) * wgt
        wsum += wgt
    return acc / wsum


def aces(x):
    return np.clip((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0, 1)


_yy, _xx = np.mgrid[0:H, 0:W].astype(f32)
_rad2 = ((_xx - W / 2) / (max(W, H) / 2)) ** 2 + ((_yy - H / 2) / (max(W, H) / 2)) ** 2
VIGN = (1 - 0.32 * _rad2 ** 1.1).astype(f32)[..., None]
_grain_rng = np.random.default_rng(99)


def post(img, t, C, R, f, bscreen, balpha, bcol):
    q = cv2.resize(img, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
    lum = q.max(-1, keepdims=True)
    qa = cv2.resize(balpha, (W // 4, H // 4), interpolation=cv2.INTER_AREA)[..., None]
    qc = cv2.resize(bcol, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
    chroma = qc / (qc.max(-1, keepdims=True) + 1e-3)
    trans = 1 - qa * (1 - 0.55 * chroma)          # stained-glass wings tint the light
    # god rays from the alien sun, occluded by the butterfly
    sc = R @ S_DIR
    if sc[2] > 0.02:
        sx, sy = W / 2 + f * sc[0] / sc[2], H / 2 - f * sc[1] / sc[2]
        lx, ly = sx / 4, sy / 4
        dist = math.hypot(lx - W / 8, ly - H / 8) / (W / 8)
        k = smoothstep(2.2, 0.8, dist)
        if k > 0.01:
            yy, xx = np.mgrid[0:H // 4, 0:W // 4].astype(f32)
            d = np.sqrt((xx + 0.5 - lx) ** 2 + (yy + 0.5 - ly) ** 2)
            rs = f * 0.0055 / 4
            sun = (30 * np.exp(-(d / max(rs, 1.0)) ** 2) + 2.0 * np.exp(-d / (rs * 3 + 1)))
            sunb = sun[..., None] * np.array([0.8, 0.95, 1.0], f32) * trans
            rays = radial_blur(sunb, lx, ly, n=110, density=0.97, decay=0.978)
            img += cv2.resize(rays, (W, H), interpolation=cv2.INTER_LINEAR) * (0.55 * k)
            # diffraction spikes
            if -50 < sx < W + 50 and -50 < sy < H + 50:
                occ = float(trans[int(np.clip(ly, 0, H // 4 - 1)), int(np.clip(lx, 0, W // 4 - 1))].mean())
                sp = np.zeros((H // 2, W // 2), f32)
                L = max(W, H) * 0.20
                for j in range(6):
                    a = math.radians(j * 60 + 12 + 4 * math.sin(t * 0.3))
                    for m in range(14):
                        p0 = (sx / 2 + math.cos(a) * L * m / 14 / 2, sy / 2 + math.sin(a) * L * m / 14 / 2)
                        p1 = (sx / 2 + math.cos(a) * L * (m + 1) / 14 / 2, sy / 2 + math.sin(a) * L * (m + 1) / 14 / 2)
                        cv2.line(sp, (int(p0[0] * 16), int(p0[1] * 16)), (int(p1[0] * 16), int(p1[1] * 16)),
                                 float((1 - m / 14) ** 2.2), 1, cv2.LINE_AA, shift=4)
                sp = cv2.GaussianBlur(sp, (0, 0), 0.8)
                img += cv2.resize(sp, (W, H), interpolation=cv2.INTER_LINEAR)[..., None] * \
                    np.array([1.6, 2.0, 2.4], f32) * occ * k
    # rays radiating from the butterfly's glowing body/wings
    if bscreen is not None:
        bx, by = bscreen[0] / 4, bscreen[1] / 4
        bright = qc * smoothstep(1.3, 3.5, qc.max(-1, keepdims=True))
        rays = radial_blur(bright, bx, by, n=80, density=0.55, decay=0.975)
        img += cv2.resize(rays, (W, H), interpolation=cv2.INTER_LINEAR) * 0.45
    # bloom
    mx_ = img.max(-1, keepdims=True)
    bp = img * smoothstep(0.7, 2.5, mx_) * np.minimum(1.0, 6.0 / np.maximum(mx_, 1e-3))
    bloom = np.zeros_like(img)
    cur = bp
    weights = [0.35, 0.35, 0.3, 0.3, 0.3, 0.25]
    for i, wgt in enumerate(weights):
        cur = cv2.resize(cur, (max(1, cur.shape[1] // 2), max(1, cur.shape[0] // 2)), interpolation=cv2.INTER_AREA)
        bl = cv2.GaussianBlur(cur, (0, 0), 1.6)
        bloom += cv2.resize(bl, (W, H), interpolation=cv2.INTER_LINEAR) * wgt
    img += bloom * 0.55
    # anamorphic streak
    q2 = cv2.resize(img, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
    st = q2 * smoothstep(6.0, 16.0, q2.max(-1, keepdims=True))
    st = cv2.GaussianBlur(st, (0, 0), sigmaX=45, sigmaY=0.7)
    img += cv2.resize(st, (W, H), interpolation=cv2.INTER_LINEAR) * np.array([0.35, 0.6, 1.2], f32) * 0.5
    # tonemap & grade
    img = img * 1.0
    xa = aces(img)
    L = (img * np.array([0.2126, 0.7152, 0.0722], f32)).sum(-1, keepdims=True)
    xl = img * (aces(L) / np.maximum(L, 1e-5))
    xl = xl / np.maximum(1.0, xl.max(-1, keepdims=True)) ** 0.85
    x = np.clip(0.45 * xa + 0.55 * xl, 0, 1)
    lumx = (x * np.array([0.2126, 0.7152, 0.0722], f32)).sum(-1, keepdims=True)
    x = np.clip(lumx + (x - lumx) * 1.12, 0, 1)
    x = x * VIGN
    # chromatic aberration (very subtle)
    for ch, s in ((0, 1.0012), (2, 0.9988)):
        M = np.array([[s, 0, W / 2 * (1 - s)], [0, s, H / 2 * (1 - s)]], f32)
        x[..., ch] = cv2.warpAffine(np.ascontiguousarray(x[..., ch]), M, (W, H), flags=cv2.INTER_LINEAR,
                                    borderMode=cv2.BORDER_REFLECT)
    x = np.power(np.clip(x, 0, 1), 1 / 2.2)
    x += _grain_rng.normal(0, 0.006, (H, W, 1)).astype(f32)
    fade = smoothstep(0.0, 1.0, t) * smoothstep(DUR, DUR - 1.4, t)
    x *= fade
    return (np.clip(x, 0, 1) * 255 + 0.5).astype(np.uint8)


# ----------------------------------------------------------------------------- frame
def render_frame(t, timing=False):
    tm = [time.time()]
    C, R, f = camera(t)
    bg = background(C, R, f, t)
    tm.append(time.time())
    P, B, _, _ = bfly_state(t)
    thor = P + B @ np.array([0, 0, 0.22])
    tcam = R @ (thor - C)
    zf = max(float(tcam[2]), 0.5)
    bscreen = (W / 2 + f * tcam[0] / tcam[2], H / 2 - f * tcam[1] / tcam[2]) if tcam[2] > 0.1 else None
    back, front = particles(C, R, f, t, zf)
    draw_points(bg, *back)
    tm.append(time.time())
    bf = render_butterfly(t, C, R, f)
    tm.append(time.time())
    balpha = np.zeros((H, W), f32)
    bcol = np.zeros((H, W, 3), f32)
    if bf is not None:
        x0, y0, rgba = bf
        h, w = rgba.shape[:2]
        h, w = min(h, H - y0), min(w, W - x0)
        reg = bg[y0:y0 + h, x0:x0 + w]
        bg[y0:y0 + h, x0:x0 + w] = rgba[:h, :w, :3] + reg * (1 - rgba[:h, :w, 3:4])
        balpha[y0:y0 + h, x0:x0 + w] = rgba[:h, :w, 3]
        bcol[y0:y0 + h, x0:x0 + w] = rgba[:h, :w, :3]
    draw_points(bg, *front)
    out = post(bg, t, C, R, f, bscreen, balpha, bcol)
    tm.append(time.time())
    if timing:
        print(f't={t:.2f} bg {tm[1]-tm[0]:.2f} parts {tm[2]-tm[1]:.2f} bfly {tm[3]-tm[2]:.2f} post {tm[4]-tm[3]:.2f}'
              f' total {tm[4]-tm[0]:.2f}', flush=True)
    return out


if __name__ == '__main__':
    mode = sys.argv[1]
    if mode == 'still':
        os.makedirs(os.path.join(HERE, 'stills'), exist_ok=True)
        for ts in sys.argv[2:]:
            t = float(ts)
            img = render_frame(t, timing=True)
            cv2.imwrite(os.path.join(HERE, 'stills', f'still_{t:05.2f}.jpg'), img[..., ::-1],
                        [cv2.IMWRITE_JPEG_QUALITY, 93])
    elif mode == 'chunk':
        i0, i1, outp = int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
        tmp = outp[:-4] + '.part.mp4'
        cmd = ['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}',
               '-r', str(FPS), '-i', '-', '-c:v', 'libx264', '-preset', os.environ.get('X264P', 'slow'), '-crf', os.environ.get('CRF', '16'), '-tune', 'film', '-x264-params', os.environ.get('X264X', 'rc-lookahead=40'),
               '-threads', '1', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', tmp]
        pr = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        t0 = time.time()
        for i in range(i0, i1):
            img = render_frame(i / FPS)
            pr.stdin.write(img.tobytes())
            if (i - i0) % 15 == 0:
                print(f'[{i0}-{i1}] frame {i} {(time.time()-t0)/(i-i0+1):.2f}s/f', flush=True)
        pr.stdin.close()
        rc = pr.wait()
        if rc == 0:
            os.replace(tmp, outp)
        print('done', outp, rc, time.time() - t0, flush=True)
