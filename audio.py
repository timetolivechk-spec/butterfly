"""Ambient space soundtrack (30 s): evolving pad + crystal chimes + whooshes, convolution reverb."""
import numpy as np
from scipy import signal
import wave, os

SR = 48000
DUR = 30.0
N = int(SR * DUR)
t = np.arange(N) / SR
rng = np.random.default_rng(42)


def midi(m):
    return 440.0 * 2 ** ((m - 69) / 12)


def env_adsr(n, a, r):
    e = np.ones(n)
    na, nr = int(a * SR), int(r * SR)
    e[:na] = np.linspace(0, 1, na) ** 2
    e[-nr:] *= np.linspace(1, 0, nr) ** 2
    return e


L = np.zeros(N)
R = np.zeros(N)

# ---- pad: chord progression, soft detuned additive voices
chords = [
    (0.0, [38, 45, 54, 61, 64]),      # Dmaj9
    (7.5, [35, 47, 54, 57, 62, 66]),  # Bm(add9)
    (15.0, [31, 43, 50, 54, 61, 64]),  # Gmaj7#11-ish
    (22.5, [33, 45, 52, 57, 59, 64]),  # Asus2 -> resolve
]
for ci, (st, notes) in enumerate(chords):
    s0 = int(max(0, st - 1.5) * SR)
    s1 = int(min(DUR, st + 7.5 + 2.5) * SR)
    n = s1 - s0
    tt = np.arange(n) / SR
    e = env_adsr(n, 2.5, 3.0)
    for k, m in enumerate(notes):
        f0 = midi(m)
        for det, pan in ((-0.07, 0.25), (0.0, 0.5), (0.08, 0.75)):
            f = f0 * 2 ** (det / 12)
            ph = rng.uniform(0, 6.28)
            v = np.zeros(n)
            for h in range(1, 7):
                v += np.sin(2 * np.pi * f * h * tt + ph * h) / h ** 1.6
            amp = 0.022 * (1.0 if m > 40 else 1.4) * (0.8 + 0.2 * np.sin(2 * np.pi * (0.1 + 0.03 * k) * tt + k))
            L[s0:s1] += v * e * amp * (1 - pan)
            R[s0:s1] += v * e * amp * pan
# slow lowpass sweep on pad
sos = signal.butter(2, 1800, 'low', fs=SR, output='sos')
L = signal.sosfilt(sos, L)
R = signal.sosfilt(sos, R)

# ---- sub swell
sub = np.sin(2 * np.pi * midi(26) * t) * 0.05 * np.clip(t / 4, 0, 1) * np.clip((DUR - t) / 4, 0, 1)
L += sub
R += sub

# ---- crystal chimes (D major pentatonic, high octaves)
scale = [74, 76, 78, 81, 83, 86, 88, 90, 93, 95]
tc = 0.6
while tc < DUR - 1.5:
    m = rng.choice(scale)
    f = midi(m)
    dur = rng.uniform(1.8, 3.2)
    n = int(dur * SR)
    s0 = int(tc * SR)
    n = min(n, N - s0)
    tt = np.arange(n) / SR
    e = np.exp(-tt / (dur * 0.28)) * (1 - np.exp(-tt / 0.004))
    v = np.sin(2 * np.pi * f * tt + 1.4 * np.sin(2 * np.pi * f * 2.0 * tt) * np.exp(-tt / 0.3)) \
        + 0.35 * np.sin(2 * np.pi * f * 2.76 * tt) * np.exp(-tt / 0.25)
    amp = rng.uniform(0.025, 0.05)
    pan = rng.uniform(0.15, 0.85)
    L[s0:s0 + n] += v * e * amp * (1 - pan)
    R[s0:s0 + n] += v * e * amp * pan
    # denser sparkles during the close-up (12-20 s)
    dens = 0.35 if 11 < tc < 20 else 0.7
    tc += rng.uniform(0.5, 1.2) * dens * 1.6

# ---- whooshes on big camera moves
for (tw, dur, f_lo, f_hi, amp) in ((0.0, 4.0, 300, 2500, 0.10), (10.5, 4.0, 200, 3000, 0.12),
                                   (14.5, 3.5, 400, 4000, 0.09), (20.5, 4.0, 250, 2600, 0.10),
                                   (26.0, 4.0, 200, 2000, 0.09)):
    n = int(dur * SR)
    s0 = int(tw * SR)
    n = min(n, N - s0)
    tt = np.arange(n) / SR
    noise = rng.normal(0, 1, (2, n))
    e = np.sin(np.pi * tt / dur) ** 2
    out = np.zeros((2, n))
    # piecewise bandpass sweep
    nseg = 16
    edges = np.linspace(0, n, nseg + 1).astype(int)
    for j in range(nseg):
        fc = f_lo * (f_hi / f_lo) ** (np.sin(np.pi * (j + 0.5) / nseg))
        sosb = signal.butter(2, [fc * 0.6, fc * 1.6], 'band', fs=SR, output='sos')
        a, b = max(0, edges[j] - 2000), min(n, edges[j + 1] + 2000)
        seg = signal.sosfilt(sosb, noise[:, a:b], axis=1)
        w = np.zeros(b - a)
        ia, ib = edges[j] - a, edges[j + 1] - a
        w[ia:ib] = 1
        w = np.convolve(w, np.hanning(4001) / np.hanning(4001).sum(), 'same')
        out[:, a:b] += seg * w
    pan = np.linspace(0.2, 0.8, n) if (int(tw) % 2 == 0) else np.linspace(0.8, 0.2, n)
    L[s0:s0 + n] += out[0] * e * amp * (1 - pan) * 2
    R[s0:s0 + n] += out[1] * e * amp * pan * 2

# ---- convolution reverb
irn = int(3.8 * SR)
tir = np.arange(irn) / SR
irL = rng.normal(0, 1, irn) * np.exp(-tir / 0.9)
irR = rng.normal(0, 1, irn) * np.exp(-tir / 0.9)
sos_ir = signal.butter(1, 5000, 'low', fs=SR, output='sos')
irL, irR = signal.sosfilt(sos_ir, irL), signal.sosfilt(sos_ir, irR)
irL /= np.sqrt((irL ** 2).sum())
irR /= np.sqrt((irR ** 2).sum())
wetL = signal.fftconvolve(L, irL)[:N]
wetR = signal.fftconvolve(R, irR)[:N]
L = 0.6 * L + 0.9 * wetL
R = 0.6 * R + 0.9 * wetR

# fades + soft limiter
fade = np.clip(t / 1.2, 0, 1) * np.clip((DUR - t) / 2.0, 0, 1)
L *= fade
R *= fade
pk = max(np.abs(L).max(), np.abs(R).max())
L, R = L / pk * 0.95, R / pk * 0.95
L, R = np.tanh(L * 1.2) / np.tanh(1.2), np.tanh(R * 1.2) / np.tanh(1.2)
L, R = L * 0.89, R * 0.89
st = (np.stack([L, R], 1) * 32767).astype(np.int16)
with wave.open(os.path.join(os.path.dirname(__file__), 'soundtrack.wav'), 'wb') as w:
    w.setnchannels(2)
    w.setsampwidth(2)
    w.setframerate(SR)
    w.writeframes(st.tobytes())
print('ok', st.shape)
