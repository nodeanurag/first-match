# First Match

An 8.0-second, 1280×960 (4:3), 60 fps seamless New Year animation loop.

> *A matchstick strikes with friction sparks and curls `2026` into its smoke, splits into crossed bonfire logs under five roaring flames, launches a shooting star that draws `2027` across plum-indigo clouds, and dives straight back into the glowing match head.*

![First Match looping preview](first-match.webp)

[Master MP4 (20.1 MB, CRF 16)](first-match.mp4) · [Share MP4 (3.1 MB, CRF 23)](first-match-share.mp4)

![Six key stills from First Match](stills.jpg)

## Storyboard & timing

The loop runs **480 frames** at **60 fps** (`8.000 s`), an exact multiple of 32 frames so packet-aligned 48 kHz AAC audio can be muxed cleanly without drift.

| Phase | Time | Frames | Action |
| --- | --- | --- | --- |
| `0.00 – 0.16` | `0.00 – 1.28 s` | `0 – 77` | Matchstick slides across a vermilion strike-strip, popping white-gold friction sparks as `2026` curls into the smoke |
| `0.16 – 0.30` | `1.28 – 2.40 s` | `77 – 144` | Fast hold rate: wooden shaft splits and settles into crossed logs while the teardrop flame blooms into five tongues |
| `0.30 – 0.50` | `2.40 – 4.00 s` | `144 – 240` | Winter bonfire roars over dark impasto water with warm amber bounce light and swirling upward embers |
| `0.50 – 0.65` | `4.00 – 5.20 s` | `240 – 312` | Fast hold rate: top flame spark breaks free and elongates into a spinning 4-point shooting star |
| `0.65 – 0.84` | `5.20 – 6.72 s` | `312 – 403` | Comet streaks across cool indigo clouds with molten gold, tangerine, cream, and ice-blue ribbons beneath hand-drawn `2027` |
| `0.84 – 1.00` | `6.72 – 8.00 s` | `403 – 479` | Star dives sharply down and contracts straight back into the match head for a seamless loop cut |

## Architecture & visual pipeline

- **Two independent clocks:** Hand-drawn crayon layers hold for 4–7 frames (`FAST` intervals tighten redraws during transitions) with locked paper tooth so lines never buzz, while the painted oil panorama scrolls smoothly at 60 fps.
- **Spring-mass pen simulator (`engine/pen.py`):** A Numba-compiled damped spring chases resampled control polylines so corners round organically, fast strokes thin out, slow bends pool thicker pigment, and lifted-pen breaks add authentic crayon rhythm. Strokes render through a **2× supersampled anti-aliased OpenCV pipeline** (replacing `skia-python` to avoid native crashes on Windows Python 3.13) followed by procedural paper-tooth masking.
- **Procedural seamless impasto paint (`scripts/paint_panorama.py`):** Generates the `2560 × 960` midnight-plum, indigo, and burnt-umber panorama strictly periodically in Python using flat-ended palette-knife quads wrapping modulo width, soft cloud underpainting, directional side-lit paint ridges, smeared horizon reflections, and faint canvas weave (**edge diff: `1.47`**). Zero external API cost.
- **Hand-drawn typography (`scene.py`):** `2026` and `2027` are single-stroke polylines fed through the same spring-mass pen, wobble, taper, and tooth pipeline as the fire and star rather than system fonts.
- **Composite & finishing (`engine/compositor.py`, `scene.py`):** Sub-pixel wrapping panorama scrolling, soft ink drop shadow, warm hearth bloom and cool meteor glow keyed to scene phase, brief painterly flash stamps, subtle vignette, highlight roll-off, canvas weave modulation, and 2-frame held analog grain.

## Palette

| Role | RGB | Usage |
| --- | --- | --- |
| Molten Gold | `(255, 200, 58)` | Primary flame, star core accent, `2026`/`2027` strokes |
| Tangerine | `(255, 134, 42)` | Central roaring flame, comet ribbon, underline flick |
| Vermilion | `(255, 76, 48)` | Match head, strike-strip, outer fire tongues, embers |
| Bone Cream | `(255, 246, 214)` | Hot core flames, friction sparks, comet lead trail |
| Ice Blue | `(132, 220, 255)` | Celestial flash, meteor tail highlight, `7` accent |
| Warm Wood | `(212, 168, 118)` | Match shaft morphing into crossed bonfire logs |

## Repository layout

```text
first-match/
├── assets/
│   └── fm_panorama.png      # Generated 2560x960 seamless impasto oil strip
├── engine/
│   ├── check.py             # Contact sheet and loop-seam diagnostics
│   ├── compositor.py        # Panorama wrapping, drop-shadow blend, hold scheduler
│   ├── pen.py               # Numba spring-pen simulator, OpenCV rasterizer, paper tooth
│   └── render.py            # Scene runner and FFmpeg libx264 BT.709 encoder
├── scripts/
│   └── paint_panorama.py    # Deterministic generator for assets/fm_panorama.png
├── scene.py                 # First Match animation, morphs, glyphs, and frame finishing
├── requirements.txt         # Pinned Python dependencies
├── first-match.mp4          # Master render (1280x960, 60 fps, CRF 16)
├── first-match-share.mp4    # Compressed share render (CRF 23)
├── first-match.webp         # Looping 20 fps preview
├── stills.jpg               # 6-panel story poster
└── review.jpg               # 20-frame contact sheet decoded from first-match.mp4
```

## Measured loop check

Output from `python engine/check.py first-match.mp4 review.jpg` (see [review.jpg](review.jpg)):

```text
1280 × 960 60/1 fps 480 frames 8.000000 seconds
mean pixel change: join 4.03, ordinary median 2.52, p99 5.46
silent
```

The `479 → 0` loop join (`4.03`) stays well below the ordinary `p99` frame-to-frame change (`5.46`).

## Rebuild from scratch

Requires **Python 3.12 or 3.13** and **FFmpeg / ffprobe** with `libx264` on `PATH`.

```sh
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS / Linux: source .venv/bin/activate
python -m pip install -r requirements.txt

# 1. Regenerate the seamless 2560x960 impasto backdrop (optional — already in assets/)
python scripts/paint_panorama.py

# 2. Preview specific key frames
python engine/render.py scene.py keys --frames 0 38 182 260 355 422

# 3. Render the full 480-frame 60 fps master MP4
python engine/render.py scene.py first-match.mp4 --crf 16

# 4. Run seam diagnostics and generate a contact sheet
python engine/check.py first-match.mp4 review.jpg

# 5. Optional smaller share copy
ffmpeg -y -i first-match.mp4 -c:v libx264 -crf 23 -preset slow \
  -pix_fmt yuv420p -colorspace bt709 -color_primaries bt709 -color_trc bt709 \
  -movflags +faststart first-match-share.mp4
```

## License

The `engine/` utilities are adapted from MIT-licensed code:

```text
MIT License

Copyright (c) 2026 shubhu121

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
