"""Generate the strictly periodic seamless impasto oil panorama (2560x960) for First Match.

Run from the repository root:
    python scripts/paint_panorama.py
"""

from pathlib import Path
import cv2
import numpy as np


def _draw_periodic_slab(canvas, bump, cx, cy, half_l, half_w, ang_deg, color_bgr, depth, w_per):
    """Draw a flat-ended palette-knife oil slab wrapping cleanly across x=0/W."""
    rad = np.deg2rad(ang_deg)
    ca, sa = np.cos(rad), np.sin(rad)
    corners = np.array([
        [-half_l, -half_w],
        [half_l * 0.94, -half_w * 0.88],
        [half_l, half_w],
        [-half_l * 0.96, half_w * 0.92],
    ], np.float32)
    rot = np.array([[ca, -sa], [sa, ca]], np.float32)
    pts = corners @ rot.T
    bound = int(np.max(np.abs(pts[:, 0])) + 4)
    xs = [cx]
    if cx - bound < 0:
        xs.append(cx + w_per)
    if cx + bound >= w_per:
        xs.append(cx - w_per)
    for x in xs:
        poly = np.round(pts + np.array([x, cy], np.float32)).astype(np.int32)
        cv2.fillConvexPoly(canvas, poly, color_bgr, cv2.LINE_AA)
        cv2.fillConvexPoly(bump, poly, float(depth), cv2.LINE_AA)
        p0 = (int(poly[0, 0]), int(poly[0, 1]))
        p1 = (int(poly[1, 0]), int(poly[1, 1]))
        cv2.line(bump, p0, p1, float(min(1.0, depth + 0.30)), max(1, int(half_w * 0.35)), cv2.LINE_AA)


def _apply_impasto_lighting(rgb_u8, bump, light_dir=(-0.55, -0.78)):
    h, w = bump.shape
    b_s = cv2.GaussianBlur(bump, (0, 0), 1.6)
    gx = (np.roll(b_s, -1, axis=1) - np.roll(b_s, 1, axis=1)) * 0.5
    gy = np.gradient(b_s, axis=0)
    lx, ly = light_dir
    shade = np.clip((gx * lx + gy * ly) * 3.4, -0.32, 0.36)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    weave = 0.020 * (np.sin(xx * 2 * np.pi / 4.8) * np.sin(yy * 2 * np.pi / 4.8))
    f = rgb_u8.astype(np.float32) / 255.0
    f = f * (1.0 + shade[..., None] + weave[..., None])
    spec = np.clip((shade - 0.18) * 1.1, 0.0, 0.14)
    f = f + spec[..., None] * np.array([0.85, 0.88, 0.94], np.float32)
    return (np.clip(f, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)


def paint_first_match(out_path: Path, W=2560, H=960, horizon_frac=0.73, seed=101):
    rng = np.random.default_rng(seed)
    hy = int(H * horizon_frac)
    canvas = np.zeros((H, W, 3), np.uint8)
    bump = np.full((H, W), 0.35, np.float32)

    sky_top, sky_bot = (14, 15, 30), (40, 28, 42)
    ground_top, ground_bot = (22, 18, 26), (9, 8, 16)
    sky_palette = [
        (18, 18, 36), (28, 22, 42), (38, 26, 44), (24, 26, 48),
        (46, 30, 38), (32, 24, 48), (16, 20, 38), (44, 30, 42),
    ]
    ground_palette = [
        (22, 18, 26), (30, 22, 26), (14, 12, 20), (36, 26, 28), (18, 20, 32),
    ]
    refl_palette = [(156, 86, 38), (178, 118, 52), (118, 58, 32)]

    for y in range(hy):
        t = y / max(1, hy - 1)
        canvas[y, :] = ((1.0 - t) * np.array(sky_top, float) + t * np.array(sky_bot, float))[::-1].astype(np.uint8)
    for y in range(hy, H):
        t = (y - hy) / max(1, H - hy - 1)
        canvas[y, :] = ((1.0 - t) * np.array(ground_top, float) + t * np.array(ground_bot, float))[::-1].astype(np.uint8)

    for hl_min, hl_max, hw_min, hw_max, count, ang_mu, ang_sd in [
        (110, 240, 42, 86, 260, -14, 18),
        (58, 130, 18, 42, 480, -10, 15),
    ]:
        for _ in range(count):
            cx = rng.uniform(0, W)
            cy = rng.uniform(-20, hy - 8)
            base_c = np.array(sky_palette[int(rng.integers(0, len(sky_palette)))], float)
            ht = float((max(0.0, cy) / hy) ** 1.3)
            col = tuple(int(v) for v in np.clip(base_c + rng.uniform(-7, 7, 3) + ht * 8.0, 4, 210)[::-1])
            _draw_periodic_slab(canvas, bump, cx, cy, rng.uniform(hl_min, hl_max), rng.uniform(hw_min, hw_max), rng.normal(ang_mu, ang_sd), col, rng.uniform(0.24, 0.80), W)

    sky_soft = cv2.GaussianBlur(canvas[:hy], (0, 0), 2.2)
    canvas[:hy] = (canvas[:hy].astype(np.float32) * 0.55 + sky_soft.astype(np.float32) * 0.45).astype(np.uint8)

    for _ in range(380):
        cx = rng.uniform(0, W)
        cy = rng.uniform(0, hy - 6)
        base_c = np.array(sky_palette[int(rng.integers(0, len(sky_palette)))], float)
        col = tuple(int(v) for v in np.clip(base_c + rng.uniform(-8, 10, 3), 4, 215)[::-1])
        _draw_periodic_slab(canvas, bump, cx, cy, rng.uniform(32, 95), rng.uniform(8, 22), rng.normal(-12, 16), col, rng.uniform(0.45, 0.92), W)

    for hl_min, hl_max, hw_min, hw_max, count in [
        (100, 220, 14, 34, 340),
        (42, 110, 6, 15, 520),
    ]:
        for _ in range(count):
            cx = rng.uniform(0, W)
            cy = rng.uniform(hy - 2, H + 8)
            base_c = np.array(ground_palette[int(rng.integers(0, len(ground_palette)))], float)
            col = tuple(int(v) for v in np.clip(base_c + rng.uniform(-6, 7, 3), 4, 210)[::-1])
            _draw_periodic_slab(canvas, bump, cx, cy, rng.uniform(hl_min, hl_max), rng.uniform(hw_min, hw_max), rng.normal(0.0, 2.5), col, rng.uniform(0.32, 0.88), W)

    refl = canvas.copy()
    for _ in range(95):
        cx = rng.uniform(0, W)
        cy = rng.uniform(hy + 12, H - 18)
        base_c = np.array(refl_palette[int(rng.integers(0, len(refl_palette)))], float)
        col = tuple(int(v) for v in np.clip(base_c + rng.uniform(-10, 10, 3), 4, 230)[::-1])
        _draw_periodic_slab(refl, bump, cx, cy, rng.uniform(32, 110), rng.uniform(2, 6), rng.normal(0.0, 1.8), col, 0.65, W)
    refl_smear = cv2.GaussianBlur(np.concatenate([refl[:, -40:], refl, refl[:, :40]], axis=1), (25, 3), 5.0)[:, 40:-40]
    canvas[hy:] = (canvas[hy:].astype(np.float32) * 0.58 + refl_smear[hy:].astype(np.float32) * 0.42).astype(np.uint8)

    for _ in range(180):
        cx = rng.uniform(0, W)
        cy = hy + rng.normal(0, 3.5)
        col = tuple(int(v) for v in np.clip(np.array(sky_bot, float) * rng.uniform(0.72, 1.02) + rng.uniform(-5, 6, 3), 4, 200)[::-1])
        _draw_periodic_slab(canvas, bump, cx, cy, rng.uniform(60, 160), rng.uniform(2, 6), rng.normal(0, 1.5), col, 0.68, W)

    lit = _apply_impasto_lighting(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB), bump)
    out = cv2.cvtColor(lit, cv2.COLOR_RGB2BGR)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), out)
    diff = float(np.abs(out[:, 0].astype(float) - out[:, -1].astype(float)).mean())
    print(f"wrote {out_path}: {out.shape}, loop edge diff={diff:.2f}")


if __name__ == "__main__":
    paint_first_match(Path(__file__).resolve().parent.parent / "assets" / "fm_panorama.png")
