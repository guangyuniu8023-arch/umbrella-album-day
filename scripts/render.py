#!/usr/bin/env python3
"""Offline fixed-script renderer for `umbrella-album-day` (a08 · 相册里的这一天).

Generates a single 1080x1440 (3:4) PNG split-frame collage:
  - Upper half: dreamy pale-blue radial glow sky with grain dithering, supersampled
    umbrella canopy photo window with scalloped lobes, dark slate finial/ribs/curved handle.
  - Lower half: EXIF-corrected cover-cropped main photo (aspect-ratio preserved).
  - Decorations: crisp 4-point sparkles (white & icy blue, solid & hollow mix) and
    2 customizable short words each placed twice across upper & lower zones, respecting
    foreground face/subject safe zones via optional user mask or bundled seg_model.npz.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import sys
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageOps

try:
    import cv2  # type: ignore
except ImportError:
    cv2 = None

SKILL_ROOT = Path(__file__).resolve().parent.parent
FONTS_DIR = SKILL_ROOT / "assets" / "fonts"
SEG_MODEL_PATH = SKILL_ROOT / "assets" / "seg_model.npz"


def emit_json(payload: dict[str, Any], exit_code: int) -> int:
    print(json.dumps(payload, ensure_ascii=False))
    return exit_code


def fail(code: str, message: str, remedy: str, details: dict[str, Any] | None = None) -> int:
    return emit_json(
        {
            "status": "failed",
            "error": {
                "code": code,
                "message": message,
                "remedy": remedy,
                "details": details or {},
            },
        },
        1,
    )


def parse_hex_color(value: str, fallback: tuple[int, int, int]) -> tuple[int, int, int]:
    if not isinstance(value, str):
        return fallback
    s = value.strip().lstrip("#")
    if len(s) == 3:
        s = "".join(c * 2 for c in s)
    if len(s) != 6:
        return fallback
    try:
        return (int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16))
    except ValueError:
        return fallback


def contains_cjk(text: str) -> bool:
    for ch in text:
        cp = ord(ch)
        if (
            0x4E00 <= cp <= 0x9FFF
            or 0x3400 <= cp <= 0x4DBF
            or 0x3000 <= cp <= 0x303F
            or 0xFF00 <= cp <= 0xFFEF
        ):
            return True
    return False


def load_font(text: str, size: int, style: str = "hand") -> tuple[ImageFont.FreeTypeFont, bool]:
    candidates: list[Path]
    if contains_cjk(text):
        candidates = [
            FONTS_DIR / "ZCOOLKuaiLe-Regular.ttf",
            FONTS_DIR / "Inter-SemiBold.ttf",
            FONTS_DIR / "IndieFlower-Regular.ttf",
        ]
    elif style == "clean":
        candidates = [
            FONTS_DIR / "Inter-SemiBold.ttf",
            FONTS_DIR / "IndieFlower-Regular.ttf",
            FONTS_DIR / "ZCOOLKuaiLe-Regular.ttf",
        ]
    else:
        candidates = [
            FONTS_DIR / "IndieFlower-Regular.ttf",
            FONTS_DIR / "Inter-SemiBold.ttf",
            FONTS_DIR / "ZCOOLKuaiLe-Regular.ttf",
        ]
    for path in candidates:
        if path.is_file():
            try:
                return ImageFont.truetype(str(path), max(10, int(size))), True
            except OSError:
                continue
    return ImageFont.load_default(), False


def cover_crop_with_box(
    img: Image.Image, target_w: int, target_h: int, focus: tuple[float, float]
) -> tuple[Image.Image, tuple[int, int, int, int]]:
    src_w, src_h = img.size
    fx = float(np.clip(focus[0], 0.0, 1.0))
    fy = float(np.clip(focus[1], 0.0, 1.0))
    scale = max(target_w / src_w, target_h / src_h)
    crop_w = min(src_w, int(round(target_w / scale)))
    crop_h = min(src_h, int(round(target_h / scale)))
    cx = fx * src_w
    cy = fy * src_h
    x0 = int(round(np.clip(cx - crop_w / 2.0, 0.0, max(0.0, src_w - crop_w))))
    y0 = int(round(np.clip(cy - crop_h / 2.0, 0.0, max(0.0, src_h - crop_h))))
    box = (x0, y0, x0 + crop_w, y0 + crop_h)
    cropped = img.crop(box).resize((target_w, target_h), Image.Resampling.LANCZOS)
    return cropped, box


def load_validated_mask(mask_path: Path, expected_size: tuple[int, int]) -> np.ndarray:
    im = ImageOps.exif_transpose(Image.open(mask_path))
    if im.size != expected_size:
        raise ValueError(f"Mask dimensions {im.size} do not match source photo {expected_size}.")
    mode = im.mode
    if mode in ("1", "L"):
        arr = np.asarray(im.convert("L"), dtype=np.float32) / 255.0
    elif mode == "LA":
        a = np.asarray(im.getchannel("A"), dtype=np.float32) / 255.0
        l_ch = np.asarray(im.getchannel("L"), dtype=np.float32) / 255.0
        arr = a if (a.min() < 0.99 and a.max() > 0.01) else l_ch
    elif mode == "RGBA":
        rgba = np.asarray(im, dtype=np.float32) / 255.0
        a = rgba[:, :, 3]
        if a.min() < 0.99 and a.max() > 0.01:
            arr = a
        else:
            diff = np.maximum(
                np.abs(rgba[:, :, 0] - rgba[:, :, 1]),
                np.abs(rgba[:, :, 1] - rgba[:, :, 2]),
            )
            if float(np.mean(diff)) > 0.04:
                raise ValueError("Opaque color image was supplied as mask instead of grayscale/alpha mask.")
            arr = rgba[:, :, 0]
    elif mode == "RGB":
        rgb = np.asarray(im, dtype=np.float32) / 255.0
        diff = np.maximum(
            np.abs(rgb[:, :, 0] - rgb[:, :, 1]),
            np.abs(rgb[:, :, 1] - rgb[:, :, 2]),
        )
        if float(np.mean(diff)) > 0.04:
            raise ValueError("Color RGB image was supplied as mask instead of equal-channel grayscale mask.")
        arr = rgb[:, :, 0]
    else:
        arr = np.asarray(im.convert("L"), dtype=np.float32) / 255.0

    cov = float(np.mean(arr > 0.5))
    if cov < 0.005 or cov > 0.995:
        raise ValueError(f"Mask coverage ({cov:.3f}) is empty or full-white; invalid mask.")
    return arr


def estimate_subject_protect_map(photo_rgb: Image.Image, user_mask: np.ndarray | None) -> np.ndarray:
    """Return a [0,1] soft protection map on the cropped lower photo so stars/words avoid faces."""
    w, h = photo_rgb.size
    if user_mask is not None:
        m_img = Image.fromarray(np.clip(user_mask * 255.0, 0, 255).astype(np.uint8), mode="L")
        m_img = m_img.filter(ImageFilter.GaussianBlur(radius=max(4, int(min(w, h) * 0.02))))
        return np.asarray(m_img, dtype=np.float32) / 255.0

    # Downsample to 96x64 for fast offline inference using bundled seg_model.npz + skin cue
    sw, sh = 96, 64
    small = np.asarray(photo_rgb.resize((sw, sh), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
    r, g, b = small[:, :, 0], small[:, :, 1], small[:, :, 2]
    maxc = np.maximum(np.maximum(r, g), b)
    minc = np.minimum(np.minimum(r, g), b)
    sat = np.where(maxc > 1e-4, (maxc - minc) / np.maximum(maxc, 1e-4), 0.0)

    yy, xx = np.mgrid[0:sh, 0:sw].astype(np.float32)
    xn = xx / max(1, sw - 1)
    yn = yy / max(1, sh - 1)
    dx = np.abs(xn - 0.5) * 2.0
    rad = np.sqrt((xn - 0.5) ** 2 + (yn - 0.5) ** 2) * 1.414
    rad_c = np.exp(-2.2 * ((xn - 0.5) ** 2 + (yn - 0.45) ** 2))

    # Skin-tone probability in YCbCr-like space
    y_luma = 0.299 * r + 0.587 * g + 0.114 * b
    cb = 0.5 - 0.168736 * r - 0.331264 * g + 0.5 * b
    cr = 0.5 + 0.5 * r - 0.418688 * g - 0.081312 * b
    skin = (
        (r > 0.30)
        & (g > 0.18)
        & (b > 0.12)
        & (r > g)
        & (r > b)
        & (cb >= 0.30)
        & (cb <= 0.52)
        & (cr >= 0.52)
        & (cr <= 0.72)
    ).astype(np.float32)

    # Gradient magnitude
    gx = np.abs(np.diff(y_luma, axis=1, prepend=y_luma[:, :1]))
    gy = np.abs(np.diff(y_luma, axis=0, prepend=y_luma[:1, :]))
    grad = np.clip((gx + gy) * 3.0, 0.0, 1.0)

    # Color distance from border
    border_pixels = np.concatenate(
        [small[0, :, :], small[-1, :, :], small[:, 0, :], small[:, -1, :]], axis=0
    )
    border_med = np.median(border_pixels, axis=0)
    bdist = np.clip(np.linalg.norm(small - border_med[None, None, :], axis=2) / 1.2, 0.0, 1.0)

    prob_model = np.zeros((sh, sw), dtype=np.float32)
    if SEG_MODEL_PATH.is_file():
        try:
            d = np.load(SEG_MODEL_PATH)
            feats = np.stack(
                [r, g, b, sat, yn, 1.0 - dx, rad_c, skin, grad, bdist, dx, np.clip(rad, 0.0, 1.0)],
                axis=-1,
            )
            mu = d["mu"].astype(np.float32)
            sd = np.maximum(d["sd"].astype(np.float32), 1e-5)
            z = (feats - mu) / sd
            h1 = np.tanh(z @ d["W1"].astype(np.float32) + d["b1"].astype(np.float32))
            logits = (h1 @ d["W2"].astype(np.float32) + d["b2"].astype(np.float32))[..., 0]
            prob_model = 1.0 / (1.0 + np.exp(-np.clip(logits, -12.0, 12.0)))
        except Exception:
            prob_model = rad_c * 0.65

    # Combine MLP foreground salience with smoothed skin-region face shield
    skin_img = Image.fromarray((skin * 255.0).astype(np.uint8), mode="L").filter(
        ImageFilter.GaussianBlur(radius=4)
    )
    skin_soft = np.asarray(skin_img, dtype=np.float32) / 255.0
    combined = np.clip(0.55 * prob_model + 0.75 * skin_soft, 0.0, 1.0)
    # Keep a gentle center-portrait protection prior so central eyes/mouth stay clear
    center_prior = np.exp(-(((xn - 0.50) / 0.24) ** 2 + ((yn - 0.44) / 0.28) ** 2)) * 0.48
    combined = np.maximum(combined, center_prior)
    up = Image.fromarray((np.clip(combined, 0.0, 1.0) * 255.0).astype(np.uint8), mode="L")
    up = up.resize((w, h), Image.Resampling.BILINEAR).filter(ImageFilter.GaussianBlur(radius=10))
    return np.asarray(up, dtype=np.float32) / 255.0


def render_sky_gradient(
    w: int,
    h: int,
    center_rgb: tuple[int, int, int],
    mid_rgb: tuple[int, int, int],
    edge_rgb: tuple[int, int, int],
    rng: np.random.Generator,
) -> Image.Image:
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cx = w * 0.50
    cy = h * 0.49
    # Wide soft luminous ellipse centered behind umbrella
    rx = w * 0.46
    ry = h * 0.47
    dist = np.sqrt(((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2)
    t = np.clip(dist, 0.0, 1.35) / 1.35
    # Smooth two-stage radial falloff
    t1 = np.clip(t / 0.55, 0.0, 1.0)
    t1 = t1 * t1 * (3.0 - 2.0 * t1)
    t2 = np.clip((t - 0.45) / 0.55, 0.0, 1.0)
    t2 = t2 * t2 * (3.0 - 2.0 * t2)

    c0 = np.array(center_rgb, dtype=np.float32)
    c1 = np.array(mid_rgb, dtype=np.float32)
    c2 = np.array(edge_rgb, dtype=np.float32)

    col = c0[None, None, :] * (1.0 - t1[:, :, None]) + c1[None, None, :] * t1[:, :, None]
    col = col * (1.0 - t2[:, :, None]) + c2[None, None, :] * t2[:, :, None]

    # Subtle fine grain dithering to prevent 8-bit gradient banding
    noise = rng.normal(0.0, 1.35, size=(h, w, 3)).astype(np.float32)
    col = np.clip(col + noise, 0.0, 255.0).astype(np.uint8)
    return Image.fromarray(col, mode="RGB")


def quad_bezier(
    p0: tuple[float, float], p1: tuple[float, float], p2: tuple[float, float], steps: int = 28
) -> list[tuple[float, float]]:
    pts: list[tuple[float, float]] = []
    for i in range(steps + 1):
        t = i / steps
        mt = 1.0 - t
        x = mt * mt * p0[0] + 2.0 * mt * t * p1[0] + t * t * p2[0]
        y = mt * mt * p0[1] + 2.0 * mt * t * p1[1] + t * t * p2[1]
        pts.append((x, y))
    return pts


def build_umbrella_geometry(w: int, split_px: int) -> dict[str, Any]:
    cx = w * 0.50
    canopy_top = split_px * 0.375
    canopy_bot = split_px * 0.642
    half_span = w * 0.285
    left_tip = (cx - half_span, canopy_bot)
    right_tip = (cx + half_span, canopy_bot)
    apex = (cx, canopy_top)

    # Smooth arched left & right dome slopes meeting crisply at apex (gentle convex umbrella curve)
    left_slope = quad_bezier(apex, (cx - half_span * 0.62, canopy_top + (canopy_bot - canopy_top) * 0.24), left_tip, 36)
    right_slope = quad_bezier(right_tip, (cx + half_span * 0.62, canopy_top + (canopy_bot - canopy_top) * 0.24), apex, 36)

    # 4 scalloped concave arches along the bottom rim between 5 rib points
    rib_fracs = [-1.0, -0.50, 0.0, 0.50, 1.0]
    rib_pts: list[tuple[float, float]] = []
    for frac in rib_fracs:
        # Center rib drops subtly lower than outer tips for authentic umbrella volume
        drop = (1.0 - frac * frac) * (split_px * 0.010)
        rib_pts.append((cx + frac * half_span, canopy_bot + drop))

    scallop_pts: list[tuple[float, float]] = []
    for i in range(4):
        a = rib_pts[i]
        b = rib_pts[i + 1]
        mid_x = 0.5 * (a[0] + b[0])
        # Concave upward arch on each lobe
        arch_lift = split_px * (0.024 if i in (1, 2) else 0.020)
        ctrl = (mid_x, 0.5 * (a[1] + b[1]) - arch_lift)
        seg = quad_bezier(a, ctrl, b, 20)
        scallop_pts.extend(seg[:-1] if i < 3 else seg)

    polygon = left_slope[:-1] + scallop_pts[:-1] + right_slope[:-1]
    xs = [p[0] for p in polygon]
    ys = [p[1] for p in polygon]
    bbox = (int(math.floor(min(xs))), int(math.floor(min(ys))), int(math.ceil(max(xs))), int(math.ceil(max(ys))))
    return {
        "cx": cx,
        "apex": apex,
        "canopy_top": canopy_top,
        "canopy_bot": canopy_bot,
        "half_span": half_span,
        "rib_pts": rib_pts,
        "polygon": polygon,
        "bbox": bbox,
    }


def draw_four_point_star(
    draw: ImageDraw.ImageDraw,
    cx: float,
    cy: float,
    outer_r: float,
    inner_ratio: float,
    fill: tuple[int, int, int, int],
    scale: int = 1,
    aspect_y: float = 1.06,
) -> None:
    pts: list[tuple[float, float]] = []
    rx = outer_r * scale
    ry = outer_r * aspect_y * scale
    irx = rx * inner_ratio
    iry = ry * inner_ratio
    scx, scy = cx * scale, cy * scale
    for i in range(8):
        ang = -math.pi / 2.0 + i * (math.pi / 4.0)
        if i % 2 == 0:
            pts.append((scx + math.cos(ang) * rx, scy + math.sin(ang) * ry))
        else:
            pts.append((scx + math.cos(ang) * irx, scy + math.sin(ang) * iry))
    draw.polygon(pts, fill=fill)


def render_umbrella_hardware(
    w: int,
    h: int,
    split_px: int,
    geom: dict[str, Any],
    hardware_color: tuple[int, int, int],
    ss: int = 3,
) -> Image.Image:
    layer = Image.new("RGBA", (w * ss, h * ss), (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    cx = geom["cx"]
    apex_y = geom["canopy_top"]
    bot_y = geom["canopy_bot"]
    rib_pts = geom["rib_pts"]

    col = (*hardware_color, 255)
    hi = (
        min(255, hardware_color[0] + 46),
        min(255, hardware_color[1] + 48),
        min(255, hardware_color[2] + 54),
        200,
    )
    dark = (
        max(0, hardware_color[0] - 18),
        max(0, hardware_color[1] - 18),
        max(0, hardware_color[2] - 20),
        255,
    )

    # 1. Top finial spire (tapered slender rod rising above apex)
    tip_h = split_px * 0.135
    tip_top_y = apex_y - tip_h
    w_base = max(4.2, w * 0.0052)
    w_top = max(2.2, w * 0.0024)
    spire_poly = [
        ((cx - w_base) * ss, (apex_y + 4) * ss),
        ((cx - w_top) * ss, tip_top_y * ss),
        ((cx + w_top) * ss, tip_top_y * ss),
        ((cx + w_base) * ss, (apex_y + 4) * ss),
    ]
    draw.polygon(spire_poly, fill=col)
    draw.ellipse(
        [
            (cx - w_top * 1.1) * ss,
            (tip_top_y - w_top * 1.1) * ss,
            (cx + w_top * 1.1) * ss,
            (tip_top_y + w_top * 1.1) * ss,
        ],
        fill=col,
    )
    # Subtle highlight on left edge of spire
    draw.line(
        [((cx - w_top * 0.35) * ss, (tip_top_y + 3) * ss), ((cx - w_base * 0.35) * ss, apex_y * ss)],
        fill=hi,
        width=max(1, int(1.4 * ss)),
    )

    # 2. Delicate subtle rib accents & tiny ferrules on the canopy rim
    for rx, ry in rib_pts:
        r_dot = max(2.4, w * 0.0028) * ss
        draw.ellipse([rx * ss - r_dot, ry * ss - r_dot, rx * ss + r_dot, ry * ss + r_dot], fill=dark)

    # 3. Straight central shaft dropping cleanly down to curved J-handle at split line
    shaft_half = max(5.2, w * 0.0058)
    shaft_top = bot_y - 2.0
    hook_start_y = split_px - split_px * 0.025
    draw.rectangle(
        [(cx - shaft_half) * ss, shaft_top * ss, (cx + shaft_half) * ss, hook_start_y * ss],
        fill=col,
    )
    # Subtle metallic/wood reflection highlight along shaft
    draw.rectangle(
        [
            (cx - shaft_half * 0.45) * ss,
            (shaft_top + 6) * ss,
            (cx - shaft_half * 0.05) * ss,
            (hook_start_y - 4) * ss,
        ],
        fill=hi,
    )
    # Small decorative runner collar just below canopy
    collar_y = shaft_top + split_px * 0.042
    collar_w = shaft_half * 1.55
    draw.rounded_rectangle(
        [(cx - collar_w) * ss, (collar_y - 4) * ss, (cx + collar_w) * ss, (collar_y + 5) * ss],
        radius=3 * ss,
        fill=dark,
    )

    # 4. Sleek curved J-handle dipping slightly across the split line
    handle_r = max(21.0, w * 0.022)
    h_thick = max(9.5, w * 0.0102)
    arc_cx = cx + handle_r
    arc_cy = hook_start_y + handle_r * 0.52
    # Sample smooth J-curve polyline
    j_pts: list[tuple[float, float]] = [(cx * ss, (hook_start_y - 6) * ss)]
    steps = 36
    for i in range(steps + 1):
        ang = math.pi - (i / steps) * (math.pi * 1.08)  # from left (pi) through bottom (pi/2) to slight up-right
        px = arc_cx + math.cos(ang) * handle_r
        py = arc_cy + math.sin(ang) * handle_r
        j_pts.append((px * ss, py * ss))
    draw.line(j_pts, fill=col, width=int(round(h_thick * ss)), joint="curve")
    # Rounded end cap on handle tip
    end_x, end_y = j_pts[-1]
    cap_r = h_thick * 0.5 * ss
    draw.ellipse([end_x - cap_r, end_y - cap_r, end_x + cap_r, end_y + cap_r], fill=col)

    return layer.resize((w, h), Image.Resampling.LANCZOS)


def draw_word_with_glow(
    canvas: Image.Image,
    text: str,
    cx: float,
    cy: float,
    font_size: int,
    style: str = "hand",
    color: tuple[int, int, int] = (255, 255, 255),
) -> tuple[bool, tuple[int, int, int, int]]:
    font, ok = load_font(text, font_size, style=style)
    tmp_draw = ImageDraw.Draw(canvas)
    bbox = tmp_draw.textbbox((0, 0), text, font=font)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]
    x = int(round(cx - tw / 2.0 - bbox[0]))
    y = int(round(cy - th / 2.0 - bbox[1]))

    # Soft subtle atmospheric shadow behind white word for effortless readability
    pad = 16
    layer = Image.new("RGBA", (tw + pad * 2, th + pad * 2), (0, 0, 0, 0))
    ld = ImageDraw.Draw(layer)
    ld.text((pad - bbox[0], pad - bbox[1] + 2), text, font=font, fill=(24, 38, 62, 115))
    shadow = layer.filter(ImageFilter.GaussianBlur(radius=4.0))
    canvas.alpha_composite(shadow, dest=(x - pad + bbox[0], y - pad + bbox[1]))

    # Crisp main word
    txt_layer = Image.new("RGBA", (tw + pad * 2, th + pad * 2), (0, 0, 0, 0))
    td = ImageDraw.Draw(txt_layer)
    td.text((pad - bbox[0], pad - bbox[1]), text, font=font, fill=(*color, 250))
    canvas.alpha_composite(txt_layer, dest=(x - pad + bbox[0], y - pad + bbox[1]))
    placed_box = (x + bbox[0], y + bbox[1], x + bbox[2], y + bbox[3])
    return ok, placed_box


def choose_safest_point(
    candidates: list[tuple[float, float]],
    protect_map: np.ndarray,
    split_px: int,
    box_w: int,
    box_h: int,
    avoid_points: list[tuple[float, float]] | None = None,
) -> tuple[float, float]:
    h, w = protect_map.shape
    best_pt = candidates[0]
    best_score = 1e9
    for cx, cy in candidates:
        ly = cy - split_px
        x0 = max(0, int(round(cx - box_w * 0.55)))
        x1 = min(w, int(round(cx + box_w * 0.55)))
        y0 = max(0, int(round(ly - box_h * 0.55)))
        y1 = min(h, int(round(ly + box_h * 0.55)))
        if x1 <= x0 or y1 <= y0:
            score = 1.0
        else:
            patch = protect_map[y0:y1, x0:x1]
            score = float(np.mean(patch)) * 0.7 + float(np.max(patch)) * 0.3
        if avoid_points:
            for ax, ay in avoid_points:
                dist = math.hypot(cx - ax, cy - ay)
                if dist < 130:
                    score += (130 - dist) / 130.0 * 0.8
        if score < best_score:
            best_score = score
            best_pt = (cx, cy)
    return best_pt


def resolve_input_photos(cfg: dict[str, Any]) -> list[str]:
    photos: list[str] = []
    if isinstance(cfg.get("photos"), list):
        photos = [str(p).strip() for p in cfg["photos"] if str(p).strip()]
    elif isinstance(cfg.get("photo"), str) and cfg["photo"].strip():
        photos = [cfg["photo"].strip()]
    if not photos:
        p1 = str(cfg.get("bottom_photo", "")).strip()
        p2 = str(cfg.get("canopy_photo", "")).strip()
        if p1:
            photos.append(p1)
        if p2:
            photos.append(p2)
    return photos


def load_config(args: argparse.Namespace) -> dict[str, Any]:
    if args.config_json:
        return json.loads(args.config_json)
    if args.config:
        if args.config == "-":
            return json.load(sys.stdin)
        return json.loads(Path(args.config).read_text(encoding="utf-8"))
    return {}


def main() -> int:
    parser = argparse.ArgumentParser(description="Render umbrella-album-day (a08) PNG collage.")
    parser.add_argument("--out", required=True, help="Output directory path (relative to workspace).")
    parser.add_argument("--config-json", default="", help="Inline JSON configuration string.")
    parser.add_argument("--config", default="", help="Path to JSON config file or '-' for stdin.")
    args = parser.parse_args()

    try:
        cfg = load_config(args)
    except Exception as exc:
        return fail("INVALID_CONFIG_JSON", f"Failed to parse JSON config: {exc}", "Provide a valid JSON object via --config-json.")

    if not isinstance(cfg, dict):
        return fail("INVALID_CONFIG_TYPE", "Configuration root must be a JSON object.", "Pass a JSON object.")

    photo_paths = resolve_input_photos(cfg)
    if not photo_paths:
        return fail(
            "MISSING_PHOTO",
            "At least one photo path is required in `photos`.",
            "Pass `photos: [\"path/to/bottom.jpg\", \"path/to/canopy.jpg\"]` (or 1 photo).",
        )

    cwd = Path.cwd()
    resolved_photos: list[Path] = []
    for raw_p in photo_paths[:2]:
        p = Path(raw_p)
        if not p.is_absolute():
            p = cwd / p
        if not p.is_file():
            return fail(
                "PHOTO_NOT_FOUND",
                f"Photo file does not exist: {raw_p}",
                "Upload the photo to the sandbox workspace and pass its real relative path.",
                {"path": raw_p},
            )
        resolved_photos.append(p)

    try:
        bottom_src = ImageOps.exif_transpose(Image.open(resolved_photos[0])).convert("RGB")
        canopy_src = (
            ImageOps.exif_transpose(Image.open(resolved_photos[1])).convert("RGB")
            if len(resolved_photos) >= 2
            else bottom_src.copy()
        )
    except Exception as exc:
        return fail("PHOTO_DECODE_ERROR", f"Cannot decode input image: {exc}", "Provide valid JPEG/PNG/WebP images.")

    w = int(cfg.get("width", 1080))
    h = int(cfg.get("height", 1440))
    w = max(540, min(2160, w))
    h = max(720, min(2880, h))

    split_ratio = float(cfg.get("split_y", cfg.get("splitY", 0.50)))
    split_ratio = float(np.clip(split_ratio, 0.36, 0.64))
    split_px = int(round(h * split_ratio))
    lower_h = h - split_px

    # Parse focus coordinates
    raw_focus = cfg.get("focus")
    bottom_focus = (0.50, 0.36)
    canopy_focus = (0.50, 0.45) if len(resolved_photos) >= 2 else (0.50, 0.30)
    if isinstance(raw_focus, list) and raw_focus:
        if isinstance(raw_focus[0], (list, tuple)) and len(raw_focus[0]) >= 2:
            bottom_focus = (float(raw_focus[0][0]), float(raw_focus[0][1]))
            if len(raw_focus) >= 2 and isinstance(raw_focus[1], (list, tuple)) and len(raw_focus[1]) >= 2:
                canopy_focus = (float(raw_focus[1][0]), float(raw_focus[1][1]))
        elif isinstance(raw_focus[0], (int, float)) and len(raw_focus) >= 2:
            bottom_focus = (float(raw_focus[0]), float(raw_focus[1]))
    raw_cf = cfg.get("canopy_focus", cfg.get("canopyFocus"))
    if isinstance(raw_cf, (list, tuple)) and len(raw_cf) >= 2:
        canopy_focus = (float(raw_cf[0]), float(raw_cf[1]))

    # Optional foreground mask validation
    user_mask_cropped: np.ndarray | None = None
    bottom_cropped, bottom_crop_box = cover_crop_with_box(bottom_src, w, lower_h, bottom_focus)
    raw_mask = cfg.get("mask")
    if isinstance(raw_mask, str) and raw_mask.strip():
        mp = Path(raw_mask.strip())
        if not mp.is_absolute():
            mp = cwd / mp
        if not mp.is_file():
            return fail("MASK_NOT_FOUND", f"Mask file not found: {raw_mask}", "Pass a valid relative path or omit `mask`.")
        try:
            full_mask = load_validated_mask(mp, bottom_src.size)
            m_pil = Image.fromarray((full_mask * 255.0).astype(np.uint8), mode="L")
            m_crop = m_pil.crop(bottom_crop_box).resize((w, lower_h), Image.Resampling.LANCZOS)
            user_mask_cropped = np.asarray(m_crop, dtype=np.float32) / 255.0
        except Exception as exc:
            return fail("INVALID_MASK", str(exc), "Supply a same-size grayscale/alpha foreground mask or omit `mask`.")

    # Parse texts (2 short words, each placed twice)
    raw_text = cfg.get("text", ["Color", "Walk"])
    if isinstance(raw_text, str):
        words = [raw_text.strip() or "Color", "Walk"]
    elif isinstance(raw_text, list):
        words = [str(t).strip() for t in raw_text if str(t).strip()]
        if not words:
            words = ["Color", "Walk"]
        elif len(words) == 1:
            words = [words[0], words[0]]
        else:
            words = words[:2]
    else:
        words = ["Color", "Walk"]

    # Palettes
    sky_cfg = cfg.get("sky_palette", cfg.get("palette", {}))
    if not isinstance(sky_cfg, dict):
        sky_cfg = {}
    sky_center = parse_hex_color(sky_cfg.get("center", "#d7e7f6"), (215, 231, 246))
    sky_mid = parse_hex_color(sky_cfg.get("mid", "#a7c6e4"), (167, 198, 228))
    sky_edge = parse_hex_color(sky_cfg.get("edge", "#7aa0ca"), (122, 160, 202))
    hw_color = parse_hex_color(sky_cfg.get("handle", "#2c2e3b"), (44, 46, 59))

    star_cfg = cfg.get("star_palette", cfg.get("starPalette", {}))
    if not isinstance(star_cfg, dict):
        star_cfg = {}
    star_white = parse_hex_color(star_cfg.get("white", "#ffffff"), (255, 255, 255))
    star_blue = parse_hex_color(star_cfg.get("accent", "#4bb2ff"), (75, 178, 255))

    seed = int(cfg.get("seed", 42))
    rng = np.random.default_rng(seed)

    # 1. Build base canvas: upper radial sky + lower cover-cropped photo
    canvas = Image.new("RGBA", (w, h), (255, 255, 255, 255))
    sky_img = render_sky_gradient(w, split_px, sky_center, sky_mid, sky_edge, rng)
    canvas.paste(sky_img.convert("RGBA"), (0, 0))
    canvas.paste(bottom_cropped.convert("RGBA"), (0, split_px))

    # 2. Delicate stardust specks in the upper sky (blur alpha channel only to avoid dark fringes!)
    dust_alpha = Image.new("L", (w, split_px), 0)
    dd = ImageDraw.Draw(dust_alpha)
    for _ in range(44):
        dx = float(rng.uniform(w * 0.03, w * 0.97))
        dy = float(rng.uniform(split_px * 0.03, split_px * 0.96))
        rad = float(rng.uniform(1.4, 3.6)) * (w / 1080.0)
        alpha = int(rng.integers(105, 235))
        dd.ellipse([dx - rad, dy - rad, dx + rad, dy + rad], fill=alpha)
    dust_alpha_soft = dust_alpha.filter(ImageFilter.GaussianBlur(radius=0.9))
    dust_soft = Image.new("RGBA", (w, split_px), (255, 255, 255, 255))
    dust_soft.putalpha(dust_alpha_soft)
    canvas.alpha_composite(dust_soft, dest=(0, 0))

    # 3. Supersampled (3x) umbrella canopy mask filled with photo 2
    geom = build_umbrella_geometry(w, split_px)
    ss = 3
    canopy_mask_hi = Image.new("L", (w * ss, split_px * ss), 0)
    cmd = ImageDraw.Draw(canopy_mask_hi)
    poly_hi = [(x * ss, y * ss) for x, y in geom["polygon"]]
    cmd.polygon(poly_hi, fill=255)
    canopy_mask = canopy_mask_hi.resize((w, split_px), Image.Resampling.LANCZOS)

    # Soft subtle atmospheric shadow under canopy onto blue sky
    canopy_shadow = Image.new("RGBA", (w, split_px), (42, 68, 102, 0))
    sh_alpha = canopy_mask.filter(ImageFilter.GaussianBlur(radius=12))
    sh_arr = (np.asarray(sh_alpha, dtype=np.float32) * 0.18).astype(np.uint8)
    canopy_shadow.putalpha(Image.fromarray(sh_arr, mode="L"))
    canvas.alpha_composite(canopy_shadow, dest=(0, 6))

    # Crop canopy photo cleanly into canopy bbox
    bx0, by0, bx1, by1 = geom["bbox"]
    bw, bh = max(1, bx1 - bx0), max(1, by1 - by0)
    canopy_crop, _ = cover_crop_with_box(canopy_src, bw, bh, canopy_focus)
    canopy_full = Image.new("RGBA", (w, split_px), (0, 0, 0, 0))
    canopy_full.paste(canopy_crop.convert("RGBA"), (bx0, by0))

    # Subtle curved rib sheen lines inside canopy for authentic umbrella depth
    rib_overlay = Image.new("RGBA", (w * ss, split_px * ss), (0, 0, 0, 0))
    rd = ImageDraw.Draw(rib_overlay)
    apex_pt = geom["apex"]
    for rx, ry in geom["rib_pts"][1:-1]:
        ctrl_x = 0.5 * (apex_pt[0] + rx) + (rx - apex_pt[0]) * 0.12
        ctrl_y = 0.5 * (apex_pt[1] + ry) - split_px * 0.015
        pts_rib = [(px * ss, py * ss) for px, py in quad_bezier(apex_pt, (ctrl_x, ctrl_y), (rx, ry), 24)]
        rd.line(pts_rib, fill=(32, 40, 56, 72), width=max(2, int(2.2 * ss)))
    rib_small = rib_overlay.resize((w, split_px), Image.Resampling.LANCZOS)
    canopy_full = Image.alpha_composite(canopy_full, rib_small)
    canopy_full.putalpha(canopy_mask)
    canvas.alpha_composite(canopy_full, dest=(0, 0))

    # 4. Supersampled umbrella finial, ribs, shaft & curved J-handle
    hw_layer = render_umbrella_hardware(w, h, split_px, geom, hw_color, ss=3)
    canvas.alpha_composite(hw_layer, dest=(0, 0))

    # 5. Compute foreground face/subject safe zone on lower half
    protect_map = estimate_subject_protect_map(bottom_cropped, user_mask_cropped)

    # 6. Draw 4-point sparkles (solid white, icy blue with white glint, hollow stars)
    star_hi = Image.new("RGBA", (w * ss, h * ss), (0, 0, 0, 0))
    sd_draw = ImageDraw.Draw(star_hi)
    s_scale = w / 1080.0

    # Upper half sparkles (cleanly flanking umbrella shaft & words)
    upper_stars = [
        (w * 0.398, split_px * 0.822, 23.0 * s_scale, "white_solid"),
        (w * 0.556, split_px * 0.746, 20.0 * s_scale, "white_solid"),
        (w * 0.608, split_px * 0.902, 22.0 * s_scale, "white_solid"),
        (w * 0.270, split_px * 0.720, 11.0 * s_scale, "white_hollow"),
        (w * 0.742, split_px * 0.765, 11.0 * s_scale, "white_hollow"),
    ]

    # Lower half sparkles: match a08 rhythm while gently avoiding high-protection face center
    raw_lower_stars = [
        (0.268, 0.235, 31.0, "white_solid"),
        (0.805, 0.130, 29.0, "blue_glint"),
        (0.880, 0.315, 25.0, "blue_glint"),
        (0.470, 0.325, 23.0, "blue_glint"),
        (0.775, 0.285, 18.0, "white_solid"),
        (0.498, 0.555, 21.0, "white_solid"),
        (0.840, 0.535, 22.0, "blue_glint"),
        (0.930, 0.535, 24.0, "blue_glint"),
        (0.580, 0.700, 18.0, "white_solid"),
        (0.892, 0.680, 30.0, "white_solid"),
        (0.740, 0.755, 22.0, "blue_glint"),
        (0.835, 0.835, 20.0, "white_solid"),
        (0.665, 0.910, 26.0, "blue_glint"),
        (0.938, 0.885, 28.0, "white_solid"),
        (0.145, 0.690, 15.0, "white_hollow"),
        (0.185, 0.855, 18.0, "white_solid"),
    ]

    lower_stars: list[tuple[float, float, float, str]] = []
    for fx, fy, rad_base, kind in raw_lower_stars:
        sx_px = w * fx
        sy_px = split_px + lower_h * fy
        ly_i = int(np.clip(round(lower_h * fy), 0, lower_h - 1))
        lx_i = int(np.clip(round(sx_px), 0, w - 1))
        occ = float(protect_map[ly_i, lx_i])
        if occ > 0.66:
            # Gently nudge horizontally outward away from center face/subject
            shift_dir = -1.0 if fx < 0.50 else 1.0
            for step in (0.08, 0.14, 0.20):
                nfx = float(np.clip(fx + shift_dir * step, 0.06, 0.94))
                nlx = int(np.clip(round(w * nfx), 0, w - 1))
                if float(protect_map[ly_i, nlx]) < 0.55:
                    sx_px = w * nfx
                    occ = float(protect_map[ly_i, nlx])
                    break
        if occ > 0.74:
            # Still deep inside face/eye core — skip to protect portrait cleanly
            continue
        lower_stars.append((sx_px, sy_px, rad_base * s_scale, kind))

    for sx_px, sy_px, rad, kind in upper_stars + lower_stars:
        if kind == "white_solid":
            draw_four_point_star(sd_draw, sx_px, sy_px, rad, 0.27, (*star_white, 248), scale=ss)
        elif kind == "white_hollow":
            draw_four_point_star(sd_draw, sx_px, sy_px, rad, 0.28, (*star_white, 235), scale=ss)
            draw_four_point_star(sd_draw, sx_px, sy_px, rad * 0.45, 0.34, (140, 180, 220, 190), scale=ss)
        elif kind == "blue_glint":
            # Soft outer icy-blue star + crisp white bright sparkle center (faithful to a08!)
            draw_four_point_star(sd_draw, sx_px, sy_px, rad * 1.05, 0.30, (*star_blue, 245), scale=ss)
            draw_four_point_star(sd_draw, sx_px, sy_px, rad * 0.54, 0.28, (*star_white, 245), scale=ss)

    # Extra micro-sparkle glints on lower photo
    for _ in range(28):
        px = float(rng.uniform(w * 0.05, w * 0.95))
        py = float(rng.uniform(split_px + lower_h * 0.06, h - lower_h * 0.06))
        if float(protect_map[int(py - split_px), int(px)]) > 0.62:
            continue
        r_dot = float(rng.uniform(1.8, 4.2)) * s_scale
        sd_draw.ellipse(
            [(px - r_dot) * ss, (py - r_dot) * ss, (px + r_dot) * ss, (py + r_dot) * ss],
            fill=(255, 255, 255, int(rng.integers(140, 235))),
        )

    stars_img = star_hi.resize((w, h), Image.Resampling.LANCZOS)
    # Subtle soft bloom behind sparkles
    stars_glow = stars_img.filter(ImageFilter.GaussianBlur(radius=3.5))
    glow_arr = np.asarray(stars_glow, dtype=np.float32)
    glow_arr[:, :, 3] *= 0.38
    canvas.alpha_composite(Image.fromarray(glow_arr.astype(np.uint8), mode="RGBA"), dest=(0, 0))
    canvas.alpha_composite(stars_img, dest=(0, 0))

    # 7. Place the 2 customizable words TWICE (upper half + lower half), face-safe!
    font_style = str(cfg.get("font_style", "hand")).strip().lower()
    base_fs = int(round(44 * s_scale))
    glyph_ok = True

    # Upper half placements (fixed poetic balance below umbrella)
    ok1, _ = draw_word_with_glow(canvas, words[0], w * 0.345, split_px * 0.770, base_fs, style=font_style)
    ok2, _ = draw_word_with_glow(canvas, words[1], w * 0.675, split_px * 0.945, base_fs, style=font_style)
    glyph_ok = glyph_ok and ok1 and ok2

    # Lower half placements (check protect_map so never covering eyes/mouth)
    w0_candidates = [
        (w * 0.335, split_px + lower_h * 0.445),
        (w * 0.215, split_px + lower_h * 0.420),
        (w * 0.200, split_px + lower_h * 0.195),
        (w * 0.220, split_px + lower_h * 0.785),
    ]
    p_w0 = choose_safest_point(w0_candidates, protect_map, split_px, int(170 * s_scale), int(64 * s_scale))
    ok3, _ = draw_word_with_glow(canvas, words[0], p_w0[0], p_w0[1], base_fs, style=font_style)

    w1_candidates = [
        (w * 0.215, split_px + lower_h * 0.855),
        (w * 0.790, split_px + lower_h * 0.835),
        (w * 0.810, split_px + lower_h * 0.215),
        (w * 0.195, split_px + lower_h * 0.175),
    ]
    p_w1 = choose_safest_point(
        w1_candidates, protect_map, split_px, int(170 * s_scale), int(64 * s_scale), avoid_points=[p_w0]
    )
    ok4, _ = draw_word_with_glow(canvas, words[1], p_w1[0], p_w1[1], int(base_fs * 0.94), style=font_style)
    glyph_ok = glyph_ok and ok3 and ok4

    # 8. Save single final PNG
    out_dir = Path(args.out)
    if not out_dir.is_absolute():
        out_dir = cwd / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    out_name = str(cfg.get("output_name", "umbrella_album_day.png")).strip() or "umbrella_album_day.png"
    if not out_name.lower().endswith(".png"):
        out_name += ".png"
    out_path = out_dir / out_name
    canvas.convert("RGB").save(out_path, format="PNG", optimize=True)

    try:
        rel_out = out_path.resolve().relative_to(cwd.resolve()).as_posix()
    except ValueError:
        rel_out = out_path.as_posix()

    return emit_json(
        {
            "status": "success",
            "artifact": {
                "relative_path": rel_out,
                "format": "png",
                "width": w,
                "height": h,
            },
            "checks": {
                "glyph_coverage": "ok" if glyph_ok else "fallback",
                "external_network_urls": 0,
            },
            "visual_review": "not_performed",
        },
        0,
    )


if __name__ == "__main__":
    sys.exit(main())
