"""
[INPUT]: 依赖 Python 标准库 collections、dataclasses、typing；依赖 Pillow Image
[OUTPUT]: 导出 BoxRect、RedBadgeDetection、is_wechat_red_rgb、is_screen_locked_or_black、detect_row_red_badge
[POS]: p0_guard 的纯视觉红点/数字角标检测与锁屏黑屏判定模块；被 pinned_radar.py 调用
[PROTOCOL]: 变更时更新此头部，然后检查 CLAUDE.md
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Literal

from PIL import Image

BadgeKind = Literal["number", "dot"]


@dataclass(frozen=True)
class BoxRect:
    """Simple 2D integer/float rectangle in 1x image coordinates."""

    x: float
    y: float
    width: float
    height: float

    @property
    def right(self) -> float:
        return self.x + self.width

    @property
    def bottom(self) -> float:
        return self.y + self.height


@dataclass(frozen=True)
class RedBadgeDetection:
    """Visual unread badge classification for one sidebar session row."""

    has_unread: bool
    badge_type: BadgeKind | None = None
    area_px: int = 0
    white_glyph_px: int = 0
    bbox: tuple[int, int, int, int] | None = None
    confidence: float = 0.0

    def to_dict(self) -> dict[str, object]:
        return {
            "has_unread": self.has_unread,
            "badge_type": self.badge_type,
            "area_px": self.area_px,
            "white_glyph_px": self.white_glyph_px,
            "bbox": list(self.bbox) if self.bbox is not None else None,
            "confidence": self.confidence,
        }


def is_wechat_red_rgb(r: int, g: int, b: int) -> bool:
    """
    Detect WeChat unread red badge hues (`#FA5151` / `#F54E4E` / `#FF3B30`) using
    RGB + HSV saturation/hue constraints while rejecting skin tones, brown, and gray.
    """
    if r < 165:
        return False
    max_c = max(r, g, b)
    min_c = min(r, g, b)
    delta = max_c - min_c
    if max_c != r or delta < 60:
        return False
    saturation = delta / float(max_c)
    if saturation < 0.45:
        return False
    if (r - g) < 55 or (r - b) < 55:
        return False
    # Hue within ~[-22 deg, +22 deg] around pure red (0 deg)
    return abs(g - b) <= 0.38 * delta


def _is_badge_white_rgb(r: int, g: int, b: int) -> bool:
    return r >= 205 and g >= 205 and b >= 205 and max(r, g, b) - min(r, g, b) <= 35


def is_screen_locked_or_black(image: Image.Image | None) -> bool:
    """
    Return True when a captured frame is missing, tiny, pure black, or flat single-color
    (typical of macOS locked screen, powered-off display, or invalid window capture).
    """
    if image is None:
        return True
    w, h = image.size
    if w < 16 or h < 16:
        return True

    rgb = image.convert("RGB")
    px = rgb.load()
    step_x = max(1, w // 24)
    step_y = max(1, h // 24)

    lum_samples: list[float] = []
    max_lum = 0.0
    min_lum = 255.0
    for y in range(0, h, step_y):
        for x in range(0, w, step_x):
            r, g, b = px[x, y]
            lum = 0.299 * r + 0.587 * g + 0.114 * b
            lum_samples.append(lum)
            if lum > max_lum:
                max_lum = lum
            if lum < min_lum:
                min_lum = lum

    if not lum_samples:
        return True
    mean_lum = sum(lum_samples) / len(lum_samples)
    if max_lum <= 10.0 or (mean_lum <= 5.0 and (max_lum - min_lum) <= 8.0):
        return True
    # Completely flat uniform solid frame (zero UI contrast)
    if (max_lum - min_lum) <= 1.0:
        return True
    return False


def _infer_avatar_rect(row_rect: BoxRect) -> BoxRect:
    av_size = max(24.0, min(44.0, row_rect.height - 16.0))
    av_x = row_rect.x + 12.0
    av_y = row_rect.y + max(4.0, (row_rect.height - av_size) / 2.0)
    return BoxRect(av_x, av_y, av_size, av_size)


def _count_enclosed_white(
    px: object,
    red_set: set[tuple[int, int]],
    x0: int,
    y0: int,
    x1: int,
    y1: int,
) -> int:
    if (x1 - x0) < 4 or (y1 - y0) < 4:
        return 0
    white_count = 0
    for yy in range(y0 + 1, y1):
        row_reds = [xx for xx in range(x0, x1 + 1) if (xx, yy) in red_set]
        if len(row_reds) < 2:
            continue
        left_r = row_reds[0]
        right_r = row_reds[-1]
        for xx in range(left_r + 1, right_r):
            if (xx, yy) in red_set:
                continue
            r, g, b = px[xx, yy]  # type: ignore[index]
            if _is_badge_white_rgb(r, g, b):
                white_count += 1
    return white_count


def detect_row_red_badge(
    image: Image.Image,
    row_rect: BoxRect,
    avatar_rect: BoxRect | None = None,
) -> RedBadgeDetection:
    """
    Detect a WeChat unread red numeric badge or muted red dot on one sidebar row.

    Restricts connected-component search to the avatar's top-right badge zone and
    rejects red avatar backgrounds / interior avatar red noise via geometric anchoring,
    area bounds, and ROI-spill continuation checks.
    """
    img_w, img_h = image.size
    if img_w < 8 or img_h < 8:
        return RedBadgeDetection(has_unread=False)

    rgb = image.convert("RGB")
    px = rgb.load()
    av = avatar_rect if avatar_rect is not None else _infer_avatar_rect(row_rect)

    roi_x0 = max(0, int(av.x + av.width * 0.42))
    roi_x1 = min(img_w - 1, int(min(row_rect.right, av.right + max(18.0, av.width * 0.45))))
    roi_y0 = max(0, int(max(row_rect.y, av.y - max(10.0, av.height * 0.25))))
    roi_y1 = min(img_h - 1, int(av.y + av.height * 0.55))

    if roi_x1 <= roi_x0 + 2 or roi_y1 <= roi_y0 + 2:
        return RedBadgeDetection(has_unread=False)

    # Collect red pixels inside the top-right badge ROI.
    red_pixels: set[tuple[int, int]] = set()
    for y in range(roi_y0, roi_y1 + 1):
        for x in range(roi_x0, roi_x1 + 1):
            r, g, b = px[x, y]
            if is_wechat_red_rgb(r, g, b):
                red_pixels.add((x, y))

    if len(red_pixels) < 12:
        return RedBadgeDetection(has_unread=False)

    # 4-connected component clustering.
    visited: set[tuple[int, int]] = set()
    best: RedBadgeDetection | None = None
    best_score = -1.0

    for seed in red_pixels:
        if seed in visited:
            continue
        comp: list[tuple[int, int]] = []
        queue: deque[tuple[int, int]] = deque([seed])
        visited.add(seed)
        min_x = max_x = seed[0]
        min_y = max_y = seed[1]

        while queue:
            cx, cy = queue.popleft()
            comp.append((cx, cy))
            if cx < min_x:
                min_x = cx
            if cx > max_x:
                max_x = cx
            if cy < min_y:
                min_y = cy
            if cy > max_y:
                max_y = cy
            for nx, ny in ((cx - 1, cy), (cx + 1, cy), (cx, cy - 1), (cx, cy + 1)):
                if (nx, ny) in red_pixels and (nx, ny) not in visited:
                    visited.add((nx, ny))
                    queue.append((nx, ny))

        area = len(comp)
        comp_w = max_x - min_x + 1
        comp_h = max_y - min_y + 1
        if area < 12 or area > 850:
            continue
        if comp_w < 4 or comp_h < 4 or comp_w > 46 or comp_h > 30:
            continue
        aspect = comp_w / float(comp_h)
        if aspect < 0.55 or aspect > 2.9:
            continue

        # Reject red regions bleeding continuously from the avatar interior across ROI borders.
        if min_x <= roi_x0 and roi_x0 > 0:
            left_spill = sum(
                1
                for yy in range(min_y, max_y + 1)
                if is_wechat_red_rgb(*px[roi_x0 - 1, yy])
            )
            if left_spill >= max(3, int(comp_h * 0.4)):
                continue
        if max_y >= roi_y1 and roi_y1 + 1 < img_h:
            bottom_spill = sum(
                1
                for xx in range(min_x, max_x + 1)
                if is_wechat_red_rgb(*px[xx, roi_y1 + 1])
            )
            if bottom_spill >= max(3, int(comp_w * 0.4)):
                continue

        # Geometric anchor: a real WeChat badge sits near the top-right corner of the avatar.
        center_x = (min_x + max_x) / 2.0
        center_y = (min_y + max_y) / 2.0
        if center_x < av.x + av.width * 0.62:
            continue
        if center_y > av.y + av.height * 0.40:
            continue

        # Must touch or protrude near the top-right boundary of the avatar (not buried deep inside).
        near_right_edge = max_x >= av.right - max(4.0, av.width * 0.14)
        near_top_edge = min_y <= av.y + max(5.0, av.height * 0.16)
        if not (near_right_edge and near_top_edge):
            continue

        comp_set = set(comp)
        white_inside = _count_enclosed_white(px, comp_set, min_x, min_y, max_x, max_y)
        effective_fill = (area + white_inside) / float(comp_w * comp_h)
        if effective_fill < 0.38:
            continue

        is_number_badge = (
            white_inside >= 4
            or (comp_w >= 15 and comp_h >= 14 and white_inside >= 2)
            or (comp_w >= 20 and aspect >= 1.25 and white_inside >= 1)
        )
        badge_type: BadgeKind = "number" if is_number_badge else "dot"
        confidence = round(min(1.0, 0.70 + 0.30 * effective_fill), 3)
        score = float(area + white_inside) * confidence
        if score > best_score:
            best_score = score
            best = RedBadgeDetection(
                has_unread=True,
                badge_type=badge_type,
                area_px=area,
                white_glyph_px=white_inside,
                bbox=(min_x, min_y, max_x, max_y),
                confidence=confidence,
            )

    return best if best is not None else RedBadgeDetection(has_unread=False)
