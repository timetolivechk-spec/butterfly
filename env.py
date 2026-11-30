"""Alien deep-space environment: nebula equirect HDR, star catalogue, planet + ring textures."""
import numpy as np, cv2, math, os, time

OUT = os.path.join(os.path.dirname(__file__), 'assets')
os.makedirs(OUT, exist_ok=True)


def nrm(v):
    v = np.asarray(v, np.float64)
    return v / np.linalg.norm(v)


S_DIR = nrm([0.12, 0.12, 1.0])          # alien sun
P_DIR = nrm([-0.40, -0.16, 0.90])       # ringed planet
M_DIR = nrm([0.80, 0.22, -0.55])        # small moon
G_N = nrm([0.22, 1.0, -0.12])           # galactic plane normal


def smoothstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


class Noise3:
    def __init__(self, seed, n=64):
        self.n = n
        self.v = np.random.default_rng(seed).random(n ** 3).astype(np.float32)

    def __call__(self, p):
        n = self.n
        pf = np.floor(p)
        f = (p - pf).astype(np.float32)
        f = f * f * (3 - 2 * f)
        pi = pf.astype(np.int64)
        x0, y0, z0 = pi[..., 0] % n, pi[..., 1] % n, pi[..., 2] % n
        x1, y1, z1 = (x0 + 1) % n, (y0 + 1) % n, (z0 + 1) % n
        V = self.v
        def g(x, y, z):
            return V[(x * n + y) * n + z]
        fx, fy, fz = f[..., 0], f[..., 1], f[..., 2]
        c00 = g(x0, y0, z0) * (1 - fx) + g(x1, y0, z0) * fx
        c10 = g(x0, y1, z0) * (1 - fx) + g(x1, y1, z0) * fx
        c01 = g(x0, y0, z1) * (1 - fx) + g(x1, y0, z1) * fx
        c11 = g(x0, y1, z1) * (1 - fx) + g(x1, y1, z1) * fx
        c0 = c00 * (1 - fy) + c10 * fy
        c1 = c01 * (1 - fy) + c11 * fy
        return c0 * (1 - fz) + c1 * fz


NOISE = Noise3(1)
ROTS = [cv2.Rodrigues(np.random.default_rng(100 + i).normal(size=3))[0].astype(np.float32) for i in range(10)]


def fbm3(p, octaves=6, gain=0.5):
    s = 0.0
    a, tot = 1.0, 0.0
    q = p.astype(np.float32)
    for o in range(octaves):
        s = s + a * NOISE(q @ ROTS[o].T + o * 17.3)
        tot += a
        a *= gain
        q = q * 2.03
    return s / tot


def equirect_dirs(W, H):
    j, i = np.mgrid[0:H, 0:W].astype(np.float32)
    lon = (i + 0.5) / W * 2 * np.pi - np.pi
    lat = np.pi / 2 - (j + 0.5) / H * np.pi
    return np.stack([np.cos(lat) * np.sin(lon), np.sin(lat), np.cos(lat) * np.cos(lon)], -1).astype(np.float32)


def palette(stops, x):
    pos = np.array([p for p, _ in stops], np.float32)
    cols = np.array([c for _, c in stops], np.float32)
    return np.stack([np.interp(x, pos, cols[:, c]).astype(np.float32) for c in range(3)], -1)


def make_nebula(W=3072, H=1536):
    t0 = time.time()
    d = equirect_dirs(W, H)
    w1 = fbm3(d * 1.5 + 11.0, 5)
    w2 = fbm3(d * 1.5 + 37.0, 5)
    w3 = fbm3(d * 1.5 + 71.0, 5)
    warp = np.stack([w1, w2, w3], -1) - 0.5
    q = d * 2.3 + 2.2 * warp
    n1 = fbm3(q, 7)
    n2 = fbm3(d * 2.0 + 5.0 + 1.6 * warp[..., [1, 2, 0]], 5)
    fil = fbm3(q * 3.2 + 3.3, 5)
    dust = fbm3(d * 4.0 + 19.0 + 0.8 * warp, 6)
    print('noise', time.time() - t0)
    g = np.exp(-(d @ G_N.astype(np.float32)) ** 2 / 0.16)
    dens = smoothstep(0.36, 0.80, n1) ** 1.5 * (0.18 + 1.3 * g)
    dens *= 0.45 + 1.1 * smoothstep(0.3, 0.75, fil)
    cs = d @ S_DIR.astype(np.float32)
    near_sun = np.exp(-(1 - cs) / 0.25)
    dens *= 1 + 0.6 * near_sun
    col = palette([(0.0, (0.30, 0.06, 0.95)), (0.25, (1.0, 0.08, 0.55)), (0.45, (0.10, 0.10, 0.85)),
                   (0.62, (0.0, 0.70, 0.85)), (0.80, (0.95, 0.35, 0.10)), (1.0, (1.0, 0.10, 0.60))],
                  np.clip((n2 - 0.25) / 0.5, 0, 1))
    neb = dens[..., None] * col * 0.9
    dl = smoothstep(0.52, 0.72, dust) * g
    neb *= (1 - 0.85 * dl)[..., None]
    # faint wide glow
    neb += (0.02 + 0.05 * g)[..., None] * np.array([0.25, 0.10, 0.5], np.float32)
    # sun corona (cyan-white alien star)
    ang = np.arccos(np.clip(cs, -1, 1))
    S_COL = np.array([0.75, 0.95, 1.0], np.float32)
    corona = 1.3 * np.exp(-ang / 0.022) + 0.22 * np.exp(-ang / 0.09) + 0.04 * np.exp(-ang / 0.4)
    neb += corona[..., None] * S_COL
    neb += np.array([0.002, 0.003, 0.008], np.float32)
    print('nebula', time.time() - t0)
    return neb.astype(np.float32)


def make_stars(N=70000, seed=3):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=(N, 3))
    # concentrate a third in the galactic band
    nb = N // 3
    gn = G_N
    proj = v[:nb] - np.outer(v[:nb] @ gn, gn)
    v[:nb] = proj + np.outer(rng.normal(0, 0.12, nb), gn)
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    u = rng.random(N)
    b = 0.012 + 0.05 * u ** 3 + 3.0 * u ** 40
    cols = np.array([(0.65, 0.78, 1.0), (0.9, 0.93, 1.0), (1.0, 0.92, 0.75), (1.0, 0.72, 0.5),
                     (0.6, 1.0, 1.0), (1.0, 0.6, 0.95)], np.float32)
    ci = rng.choice(len(cols), N, p=[0.30, 0.30, 0.18, 0.1, 0.06, 0.06])
    tw = rng.random(N) * 6.28
    return v.astype(np.float32), b.astype(np.float32), cols[ci], tw.astype(np.float32)


def make_planet_tex(W=1024, H=512, seed=8):
    rng = np.random.default_rng(seed)
    j, i = np.mgrid[0:H, 0:W].astype(np.float32)
    lat = (0.5 - (j + 0.5) / H) * np.pi
    lon = (i + 0.5) / W * 2 * np.pi
    p3 = np.stack([np.cos(lat) * np.cos(lon), np.sin(lat), np.cos(lat) * np.sin(lon)], -1)
    turb = fbm3(p3 * 3.0 + 4.0, 6)
    turb2 = fbm3(p3 * np.array([2.0, 9.0, 2.0], np.float32) + 9.0, 5)
    latw = lat + 0.10 * (turb - 0.5) + 0.05 * (turb2 - 0.5)
    bands = 0.5 + 0.5 * np.sin(latw * 11.0) * np.cos(latw * 3.3 + 1.0)
    x = np.clip(bands * 0.8 + 0.2 * turb2, 0, 1)
    col = palette([(0.0, (0.05, 0.25, 0.45)), (0.25, (0.20, 0.65, 0.75)), (0.45, (0.65, 0.55, 0.85)),
                   (0.62, (0.95, 0.65, 0.55)), (0.80, (0.85, 0.35, 0.55)), (1.0, (0.35, 0.15, 0.55))], x)
    # great storm
    sl, so = -0.35, 2.4
    dd = ((lat - sl) / 0.09) ** 2 + ((lon - so) / 0.22) ** 2
    storm = np.exp(-dd)
    sw = 0.5 + 0.5 * np.sin(np.sqrt(dd) * 9 - np.arctan2(lat - sl, (lon - so) * 0.4) * 2)
    col = col * (1 - storm[..., None]) + storm[..., None] * palette(
        [(0, (1.0, 0.45, 0.25)), (1, (1.0, 0.85, 0.6))], sw)
    return (col * 0.9).astype(np.float32)


def make_ring_profile(N=2048, seed=4):
    rng = np.random.default_rng(seed)
    r = np.linspace(1.35, 2.45, N)
    a = np.zeros(N)
    for k in range(40):
        c = rng.uniform(1.35, 2.45)
        w = rng.uniform(0.005, 0.08)
        a += rng.uniform(0.1, 0.6) * np.exp(-((r - c) / w) ** 2)
    a = np.clip(a, 0, 1) * smoothstep(1.35, 1.45, r) * smoothstep(2.45, 2.3, r)
    a *= 1 - 0.95 * np.exp(-((r - 1.93) / 0.025) ** 2)  # division gap
    a += 0.08 * rng.random(N)
    a = np.clip(a, 0, 0.95)
    c = palette([(0, (0.7, 0.8, 1.0)), (0.5, (1.0, 0.85, 0.75)), (1, (0.85, 0.7, 1.0))], (r - 1.35) / 1.1)
    return a.astype(np.float32), c.astype(np.float32)


if __name__ == '__main__':
    neb = make_nebula()
    sv, sb, sc, stw = make_stars()
    ptex = make_planet_tex()
    ra, rc = make_ring_profile()
    mtex = np.clip(0.35 + 0.5 * fbm3(equirect_dirs(512, 256) * 6.0 + 2.0, 6), 0, 1)[..., None] * \
        np.array([0.75, 0.78, 0.9], np.float32)
    np.savez(os.path.join(OUT, 'env.npz'), neb=neb, sv=sv, sb=sb, sc=sc, stw=stw, ptex=ptex, ra=ra, rc=rc,
             mtex=mtex.astype(np.float32), S_DIR=S_DIR, P_DIR=P_DIR, M_DIR=M_DIR)
    prev = neb / (1 + neb)
    cv2.imwrite(os.path.join(OUT, 'prev_neb.jpg'),
                (cv2.resize(prev, (1536, 768), interpolation=cv2.INTER_AREA) ** (1 / 2.2) * 255)[..., ::-1].astype(np.uint8))
    cv2.imwrite(os.path.join(OUT, 'prev_planet.jpg'), ((ptex / (1 + ptex)) ** (1 / 2.2) * 255)[..., ::-1].astype(np.uint8))
    print('done')
