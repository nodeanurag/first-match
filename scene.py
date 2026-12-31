"""First Match — an 8.0 s seamless hand-drawn New Year loop (1280x960, 60 fps, 480 frames).

A lit matchstick strikes into flame with a curl of 2026 smoke, splits into a
crackling winter bonfire, then launches its brightest spark across the sky as
a shooting star sketching 2027 before diving straight back into the match head.
"""

from math import cos, pi, sin, tau
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
ENGINE = ROOT / "engine"
if str(ENGINE) not in sys.path:
    sys.path.insert(0, str(ENGINE))

from compositor import Panorama, holds, ink_over
from pen import ink, lift, render, resample

SIZE = (1280, 960)
W, H = SIZE
FRAMES = 480  # 8.0 s at 60 fps (exact multiple of 32 frames)
SEED = 1107
FAST = [(0.16, 0.30), (0.50, 0.65), (0.83, 0.96)]
STARTS = list(holds(FRAMES, FAST, seed=23))

# Palette — molten tangerine-gold, bone-cream cores, vermilion fire, ice-blue comet spark
GOLD = (255, 200, 58)
TANG = (255, 134, 42)
FLAME = (255, 76, 48)
CREAM = (255, 246, 214)
ICE = (132, 220, 255)
WOOD = (212, 168, 118)

_bg = None
_fin = None


def _get_bg():
    global _bg
    if _bg is None:
        _bg = Panorama(ROOT / "assets" / "fm_panorama.png", H, overlap=0.05)
    return _bg


def _get_fin():
    global _fin
    if _fin is None:
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        vig = 1.0 - 0.30 * (((xx / W - 0.5) / 0.72) ** 2 + ((yy / H - 0.5) / 0.74) ** 2) ** 1.35
        weave = 0.5 + 0.25 * np.sin(xx * tau / 4.8) + 0.25 * np.sin(yy * tau / 4.8)
        r = np.random.default_rng(15)
        weave = weave + cv2.GaussianBlur(r.normal(0, 1, (H, W)).astype(np.float32), (0, 0), 1.5) * 0.75
        grains = [
            cv2.GaussianBlur(
                np.random.default_rng(500 + k).normal(0, 1, (H + 48, W + 48)).astype(np.float32),
                (0, 0), 0.75,
            )
            for k in range(6)
        ]
        masks = []
        for seed in (301, 302, 303):
            mr = np.random.default_rng(seed)
            c = np.zeros((360, 480), np.float32)
            for _ in range(28):
                cv2.ellipse(c, (int(mr.normal(240, 82)), int(mr.normal(180, 54))),
                            (int(mr.uniform(16, 78)), int(mr.uniform(6, 24))),
                            float(mr.uniform(-40, 40)), 0, 360, float(mr.uniform(0.32, 0.92)), -1, cv2.LINE_AA)
            for _ in range(55):
                cv2.circle(c, (int(mr.normal(240, 118)), int(mr.normal(180, 82))),
                           int(mr.uniform(2, 9)), float(mr.uniform(0.4, 1.0)), -1, cv2.LINE_AA)
            masks.append(np.clip(cv2.GaussianBlur(c, (0, 0), 1.6), 0, 1))
        _fin = (vig[..., None], weave[..., None], grains, masks)
    return _fin


def ease(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def smooth_win(p, a, b, c, d):
    return float(ease((p - a) / (b - a)) * (1.0 - ease((p - c) / (d - c))))


def mix(a, b, q):
    return (1.0 - q) * np.asarray(a, float) + q * np.asarray(b, float)


def cubic(pts, n=32):
    pts = np.asarray(pts, float)
    t = np.linspace(0.0, 1.0, n)[:, None]
    return (1 - t) ** 3 * pts[0] + 3 * (1 - t) ** 2 * t * pts[1] + 3 * (1 - t) * t**2 * pts[2] + t**3 * pts[3]


def oval(center, rx, ry, a0=0.0, a1=tau * 1.18, n=32):
    t = np.linspace(a0, a1, n)
    return np.asarray(center, float) + np.column_stack((rx * np.cos(t), ry * np.sin(t)))


DIGITS = {
    "2": np.array([[0.08, 0.24], [0.24, 0.05], [0.62, 0.03], [0.88, 0.17], [0.86, 0.38], [0.62, 0.56], [0.26, 0.78], [0.06, 0.96], [0.52, 0.94], [0.94, 0.95]]),
    "0": np.array([[0.52, 0.04], [0.20, 0.16], [0.08, 0.48], [0.18, 0.84], [0.50, 0.96], [0.82, 0.84], [0.92, 0.48], [0.80, 0.15], [0.46, 0.04]]),
    "6": np.array([[0.82, 0.12], [0.56, 0.03], [0.24, 0.16], [0.09, 0.52], [0.14, 0.84], [0.46, 0.96], [0.80, 0.85], [0.88, 0.61], [0.64, 0.46], [0.28, 0.50], [0.11, 0.68]]),
    "7": np.array([[0.08, 0.08], [0.50, 0.05], [0.90, 0.06], [0.76, 0.28], [0.54, 0.62], [0.36, 0.96]]),
}


def _year_strokes(text, center, h, w_scale=0.64, spacing=0.22, tilt=-0.06, rng=None, phase_shift=0.0):
    dw = h * w_scale
    gap = h * spacing
    x0 = center[0] - (len(text) * dw + (len(text) - 1) * gap) * 0.5
    y0 = center[1] - h * 0.5
    out = []
    for idx, ch in enumerate(text):
        p = DIGITS[ch].copy()
        p[:, 0] = x0 + idx * (dw + gap) + p[:, 0] * dw
        p[:, 1] = y0 + p[:, 1] * h + sin(phase_shift + idx * 1.1) * (h * 0.04)
        p[:, 0] += (center[1] - p[:, 1]) * (-tilt)
        if rng is not None:
            p = p + rng.normal(0, h * 0.014, (1, 2))
        out.append(resample(p, 24))
    return out


def paint(phase):
    bg = _get_bg()
    f = bg.window(phase, SIZE)[..., :3].copy()
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    # Warm hearth glow during bonfire beat (p=0.22..0.58)
    fire = smooth_win(phase, 0.14, 0.28, 0.50, 0.64)
    if fire > 1e-3:
        d2 = ((xx - 640.0) / 420.0) ** 2 + ((yy - 610.0) / 300.0) ** 2
        f = f + (fire * np.exp(-d2))[..., None] * np.array([0.28, 0.12, 0.03], np.float32)
    # Cool celestial night lift during shooting-star beat (p=0.58..0.88)
    star = smooth_win(phase, 0.52, 0.66, 0.80, 0.92)
    if star > 1e-3:
        d2 = ((xx - 710.0) / 480.0) ** 2 + ((yy - 320.0) / 290.0) ** 2
        f = f + (star * np.exp(-d2))[..., None] * np.array([0.07, 0.14, 0.24], np.float32)
    return np.clip(f, 0.0, 1.0)


def _flame_tongue(base, height, half_w, lean, sway, n=24):
    """Build a lively flickering teardrop flame contour (left up to tip, down right)."""
    bx, by = base
    tip = np.array([bx + lean + sway * 1.4, by - height])
    left = cubic([[bx - half_w * 0.65, by], [bx - half_w * 1.25, by - height * 0.42], [bx - half_w * 0.5 + sway, by - height * 0.78], tip], n)
    right = cubic([tip, [bx + half_w * 0.45 + sway, by - height * 0.76], [bx + half_w * 1.20, by - height * 0.42], [bx + half_w * 0.65, by]], n)
    return np.vstack((left, right[1:]))


def _star_path(center, r_out, r_in, rot=0.0):
    pts = []
    for k in range(9):
        a = rot + k * pi / 4.0
        r = r_out if k % 2 == 0 else r_in
        pts.append([center[0] + cos(a) * r, center[1] + sin(a) * r])
    return np.array(pts, float)


def draw(phase, i, rng):
    p = phase % 1.0
    wind = tau * p
    flick = sin(9.0 * wind) + 0.5 * cos(14.0 * wind + 0.6)

    # Three-act envelopes: Match (0..0.20, 0.88..1.0) -> Bonfire (0.20..0.56) -> Shooting Star (0.56..0.88)
    q_fire = smooth_win(p, 0.16, 0.28, 0.50, 0.63)
    q_star = smooth_win(p, 0.51, 0.63, 0.82, 0.94)
    q_match = max(0.0, 1.0 - max(q_fire, q_star))

    strokes = []

    def pen(path, w=7.0, col=GOLD, speed=0.84, wob=2.0, loose=0.84, gap=0.20, alpha=1.0, slot="main", again=False):
        wp = np.asarray(path, float)
        s = ink(rng, wp, w=w, col=col, speed=speed, wob=wob, loose=loose, a=alpha, slot=slot)
        strokes.extend(lift(rng, s, prob=gap, gap=(14, 38)))
        if again:
            wp2 = wp + rng.normal(0, 4.5, wp.shape) * 0.3 + rng.normal(0, 5.0, (1, 2))
            s2 = ink(rng, wp2[::-1], w=w * 0.6, col=col, speed=speed * 1.15, wob=wob * 1.25, loose=loose * 1.1, a=alpha * 0.85, slot=slot)
            strokes.extend(lift(rng, s2, prob=0.45, gap=(16, 44)))

    # 1. Ambient falling snow/ember flecks
    for k in range(22):
        r = np.random.default_rng([101, k])
        u = (p * (2 + (k % 2)) + r.random()) % 1.0
        sx = (r.uniform(0, W) - u * 260.0) % W
        sy = (-40.0 + u * (H + 80.0)) if q_fire < 0.3 else (H + 40.0 - u * (H + 100.0))
        rad = r.uniform(2.5, 7.0)
        col = ICE if (q_star > 0.35 and k % 3 == 0) else (FLAME if (q_fire > 0.35 and k % 3 == 0) else CREAM)
        al = sin(pi * u) * (0.30 + 0.38 * max(q_fire, q_star))
        pen(oval([sx, sy], rad, rad * 0.85, 0, tau * 1.1, 12), w=2.6, col=col, speed=0.6, wob=0.7, loose=0.5, gap=0.0, alpha=al, slot="fx")

    # 2. Act 1 — Matchstick & Strike (splits smoothly into crossed bonfire logs!)
    vis_wood = 1.0 - smooth_win(p, 0.54, 0.64, 0.84, 0.94)
    if vis_wood > 0.05:
        # Subtle match slide-in strike right at p=0.02..0.08
        strike_dx = -42.0 * (1.0 - ease(p / 0.09)) if p < 0.10 else 0.0
        m_head = np.array([620.0 + strike_dx + 10.0 * sin(2 * wind), 535.0 + 10.0 * cos(3 * wind)])
        m_tail = m_head + np.array([250.0, 128.0])
        # Matchstick wood shaft morphs smoothly into first bonfire log (raised above horizon for clear read!)
        log1_a = np.array([455.0, 668.0])
        log1_b = np.array([825.0, 588.0])
        log2_a = np.array([475.0, 586.0])
        log2_b = np.array([815.0, 676.0])

        shaft_a = mix(m_head, log1_a, q_fire)
        shaft_b = mix(m_tail, log1_b, q_fire)
        if True:
            pen([shaft_a, shaft_b], w=17.0 + 9.0 * q_fire, col=WOOD, speed=0.62, wob=2.0, loose=0.68, gap=0.06, alpha=vis_wood, again=True)
            pen([shaft_a + [16, 4], shaft_b - [16, 4]], w=5.2, col=CREAM if q_fire > 0.3 else GOLD, speed=0.9, wob=2.0, loose=0.78, gap=0.25, alpha=0.65 * vis_wood)
            if q_fire > 0.12:
                pen([log2_a, log2_b], w=23.0 * q_fire, col=WOOD, speed=0.62, wob=2.2, loose=0.72, gap=0.06, alpha=min(1.0, q_fire * 1.2) * vis_wood, again=True)
                # Glowing red-orange log seam embers beneath flames
                pen([[525, 646], [640, 626], [748, 648]], w=9.5 * q_fire, col=FLAME, speed=0.80, wob=2.4, loose=0.82, gap=0.18, alpha=q_fire * vis_wood)

        # Match head bulb (phosphor tip glowing crimson-gold)
        if q_match > 0.12:
            pen(oval(m_head, 24.0, 17.0, 0, tau * 1.35, 22), w=11.0 * q_match, col=FLAME, speed=0.52, wob=1.4, loose=0.55, gap=0.0, alpha=q_match, again=True)
            pen(oval(m_head + [-3, -3], 10.0, 7.0, 0, tau * 1.2, 14), w=6.5 * q_match, col=CREAM, speed=0.55, wob=1.0, loose=0.5, gap=0.0, alpha=q_match)

        # Brief vermilion strike-strip line behind match at opening beat
        if p < 0.18:
            st_a = 1.0 - ease((p - 0.11) / 0.07)
            pen([[470, 566], [645, 535], [755, 514]], w=9.0, col=FLAME, speed=0.95, wob=2.0, loose=0.78, gap=0.25, alpha=0.55 * st_a, slot="fx")
            # Friction sparks popping on initial strike
            if p < 0.14:
                fr = np.random.default_rng(77)
                dt = p * 8.0
                for k in range(14):
                    ang = fr.uniform(-pi * 0.95, -pi * 0.15)
                    spd = fr.uniform(160, 480)
                    ts = np.linspace(max(0, dt - 0.10), dt, 7)
                    sp = np.column_stack((m_head[0] + cos(ang) * spd * ts, m_head[1] + sin(ang) * spd * ts + 260 * ts * ts))
                    pen(sp, w=fr.uniform(3.0, 6.2), col=CREAM if k % 2 == 0 else GOLD, speed=0.95, wob=1.2, loose=0.65, gap=0.0, alpha=max(0, 1.0 - dt / 1.15), slot="fx")

    # 3. Single Match Flame <-> 5-Tongue Crackling Bonfire!
    vis_flames = 1.0 - smooth_win(p, 0.56, 0.66, 0.85, 0.95)
    if vis_flames > 0.05:
        m_base = np.array([620.0 + 10.0 * sin(2 * wind), 524.0 + 10.0 * cos(3 * wind)])
        f_base = np.array([640.0, 608.0])
        base = mix(m_base, f_base, q_fire)
        # Main central roaring tongue
        h_main = 135.0 + 195.0 * q_fire + 28.0 * flick
        w_main = 44.0 + 68.0 * q_fire
        pen(_flame_tongue(base, h_main, w_main, 8.0 * sin(4 * wind), 18.0 * flick), w=10.5, col=TANG if q_fire > 0.4 else GOLD, speed=0.72, wob=2.4, loose=0.85, gap=0.14, alpha=vis_flames, again=True)
        # Hot white-gold inner core tongue
        pen(_flame_tongue(base + [0, -8], h_main * 0.62, w_main * 0.54, 4.0 * cos(5 * wind), 12.0 * flick), w=8.2, col=CREAM, speed=0.78, wob=2.0, loose=0.78, gap=0.18, alpha=0.92 * vis_flames, again=True)
        # Outer side flame tongues bloom as match becomes bonfire!
        if q_fire > 0.14:
            for ox, hf, wf, lf_x, col_f, ph_f in [
                (-105, 0.68, 0.56, -24, FLAME, 1.2),
                (108, 0.72, 0.58, 22, FLAME, 2.5),
                (-54, 0.84, 0.62, -10, GOLD, 0.7),
                (56, 0.80, 0.60, 12, GOLD, 3.1),
            ]:
                sw = 22.0 * sin(8.0 * wind + ph_f)
                t_b = base + np.array([ox * q_fire, 12.0])
                pen(_flame_tongue(t_b, h_main * hf * q_fire, w_main * wf * q_fire, lf_x, sw),
                    w=8.5, col=col_f, speed=0.78, wob=2.5, loose=0.9, gap=0.20, alpha=min(1.0, q_fire * 1.2) * vis_flames)

        # Swirling rising embers during bonfire peak
        if q_fire > 0.25:
            for ke in range(16):
                r = np.random.default_rng([333, ke])
                ue = (p * 3.5 + r.random()) % 1.0
                ex = 640.0 + (r.uniform(-125, 125) + 46.0 * sin(ue * 7.0 + ke)) * (0.4 + 0.9 * ue)
                ey = 560.0 - ue * 380.0
                L = r.uniform(14, 34)
                pen([[ex, ey], [ex + 10 * cos(ue * 6 + ke), ey - L]], w=r.uniform(3.2, 6.5),
                    col=CREAM if ke % 3 == 0 else (GOLD if ke % 2 == 0 else FLAME),
                    speed=1.05, wob=1.5, loose=0.75, gap=0.0, alpha=q_fire * sin(pi * ue), slot="fx")

    # 4. Hand-scribbled "2026" curling cleanly in match smoke (Act 1)
    q_2026 = smooth_win(p, 0.02, 0.09, 0.19, 0.26)
    if q_2026 > 0.06:
        c26 = np.array([618.0 + 14.0 * sin(2 * wind), 318.0 - 26.0 * ease(p / 0.22)])
        for idx_g, gp in enumerate(_year_strokes("2026", c26, h=58.0, w_scale=0.62, spacing=0.20, tilt=-0.06, rng=rng, phase_shift=wind * 2)):
            pen(gp, w=6.2 * q_2026, col=CREAM if idx_g == 3 else GOLD, speed=0.58, wob=1.5, loose=0.62, gap=0.12, alpha=0.92 * q_2026)

    # 5. Act 3 — Shooting Star launching from bonfire spark & streaking across sky!
    if q_star > 0.04:
        # Smooth arcing path across upper sky, then curving gracefully back down into match head!
        if p < 0.84:
            u_s = np.clip((p - 0.50) / 0.34, 0.0, 1.0)
            star_c = cubic([[640, 420], [380, 290], [660, 230], [925, 315]], 64)[int(u_s * 63)]
            vel_ang = -0.30 + 0.12 * sin(u_s * pi)
        else:
            u_d = ease((p - 0.84) / 0.13)
            star_c = mix([925, 315], [620, 535], u_d)
            vel_ang = -0.30 + u_d * 2.5

        # Long sweeping comet tail behind star core (multiple lively ribbon strokes!)
        tail_dir = np.array([-cos(vel_ang), -sin(vel_ang) + 0.28])
        tail_dir /= np.hypot(*tail_dir)
        perp = np.array([-tail_dir[1], tail_dir[0]])
        tail_len = (480.0 + 90.0 * sin(3 * wind)) * q_star
        for k_t, (off, wf, col_t, lw) in enumerate([
            (0.0, 1.0, CREAM, 10.0),
            (-22.0, 0.88, GOLD, 8.2),
            (24.0, 0.82, TANG, 7.6),
            (-42.0, 0.65, ICE, 5.4),
            (44.0, 0.60, FLAME, 5.8),
        ]):
            ts = np.linspace(0.0, 1.0, 34)
            wave = 20.0 * np.sin(ts * 6.5 - wind * 10.0 + k_t) * ts
            tp = star_c + np.outer(ts * tail_len * wf, tail_dir) + np.outer(off * ts + wave, perp)
            pen(tp, w=lw * q_star, col=col_t, speed=1.08, wob=2.4, loose=0.92, gap=0.32 if k_t > 1 else 0.16, alpha=(0.95 if k_t < 2 else 0.78) * q_star)

        # Crisp spinning 4-point shooting star core
        rot_s = wind * 3.0
        pen(_star_path(star_c, 68.0 * q_star, 18.0 * q_star, rot_s), w=9.5 * q_star, col=CREAM, speed=0.58, wob=1.6, loose=0.58, gap=0.06, alpha=q_star, again=True)
        pen(_star_path(star_c, 42.0 * q_star, 12.0 * q_star, rot_s + pi / 4), w=6.8 * q_star, col=GOLD, speed=0.62, wob=1.4, loose=0.55, gap=0.10, alpha=q_star)

        # Hand-scribbled "2027" blazing clearly above the shooting star trail (zero overlap with star core!)
        q_2027 = smooth_win(p, 0.61, 0.68, 0.80, 0.87)
        if q_2027 > 0.06:
            c27 = np.array([540.0 + 16.0 * sin(2 * wind), 210.0 - 14.0 * q_2027])
            for idx_g, gp in enumerate(_year_strokes("2027", c27, h=92.0 * (0.85 + 0.15 * q_2027), w_scale=0.65, spacing=0.22, tilt=-0.10, rng=rng, phase_shift=wind * 2)):
                col_g = ICE if idx_g == 3 else (CREAM if idx_g == 2 else GOLD)
                pen(gp, w=9.8 * q_2027, col=col_g, speed=0.58, wob=1.7, loose=0.62, gap=0.10, alpha=min(1.0, q_2027 * 1.25), again=(idx_g == 3))
            # Dynamic shooting underline flick
            pen(cubic([[375, 274], [515, 258], [625, 270], [740, 256]], 24), w=6.0 * q_2027, col=TANG, speed=1.0, wob=2.0, loose=0.8, gap=0.22, alpha=0.88 * q_2027)

    return strokes


_ink_cache = {}


def _ink_layer(i):
    if i not in _ink_cache:
        _ink_cache.clear()
        s0 = STARTS[i]
        s1 = STARTS[i + 1] if i + 1 < len(STARTS) else FRAMES
        phase = (s0 + s1) / (2.0 * FRAMES)
        rng = np.random.default_rng([SEED, i])
        _ink_cache[i] = (render(draw(phase, i, rng), W, H, rng), phase)
    return _ink_cache[i]


def _flash(f, p):
    _, _, _, masks = _get_fin()
    flashes = (
        (0.035, 0.042, 0, (620, 520), 1.0, (255, 224, 150), 0.28, -10),
        (0.240, 0.052, 1, (640, 520), 1.45, (255, 134, 52), 0.30, 8),
        (0.610, 0.052, 2, (620, 320), 1.50, (148, 224, 255), 0.28, -18),
    )
    for p0, dur, midx, xy, sc, col, al, rot_deg in flashes:
        if p0 <= p < p0 + dur:
            M = masks[midx]
            mh, mw = M.shape
            k = (p - p0) / dur
            A = cv2.getRotationMatrix2D((mw / 2, mh / 2), rot_deg + k * 8.0, sc * (0.94 + 0.16 * k))
            A[:, 2] += np.array(xy) - np.array([mw / 2, mh / 2])
            a = cv2.warpAffine(M, A, (W, H), flags=cv2.INTER_LINEAR)[..., None] * al * (1.0 - 0.55 * k)
            tint = np.array(col, np.float32) / 255.0
            f = f * (1.0 - a) + a * tint * (0.60 + 0.40 * np.clip(f.mean(2, keepdims=True) * 1.9, 0.0, 1.0))
    return f


def frame(n):
    p = n / FRAMES
    i = int(np.searchsorted(STARTS, n, side="right")) - 1
    layer, _ = _ink_layer(i)
    f = paint(p)
    f = _flash(f, STARTS[i] / FRAMES + 1e-6)
    vig, weave, grains, _ = _get_fin()
    f = f * vig * 1.12
    f = np.where(f > 0.82, 0.82 + (1.0 - np.exp(-(f - 0.82) / 0.18)) * 0.18, f)
    f = ink_over(f, layer)
    f = f * (1.0 + 0.036 * (weave - 0.5))
    gr = grains[(n // 2) % len(grains)]
    rg = np.random.default_rng(n // 2)
    oy, ox = rg.integers(0, 48, 2)
    luma = f.mean(2)
    f = f + (gr[oy : oy + H, ox : ox + W] * (0.015 + 0.024 * np.sqrt(np.clip(luma, 0.0, 1.0))))[..., None]
    return (np.clip(f, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
