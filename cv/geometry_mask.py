from __future__ import annotations

from typing import Any

import cv2
import numpy as np


def _bytes_to_bgr(img_bytes: bytes) -> np.ndarray | None:
    arr = np.frombuffer(img_bytes, dtype=np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


def _bgr_to_png(bgr: np.ndarray) -> bytes | None:
    ok, buf = cv2.imencode(".png", bgr)
    return buf.tobytes() if ok else None


def _order_points(pts: np.ndarray) -> np.ndarray:
    rect = np.zeros((4, 2), dtype=np.float32)
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect


def egiklik_ve_perspektif_duzelt(img_bytes: bytes) -> dict[str, Any]:
    bgr = _bytes_to_bgr(img_bytes)
    if bgr is None:
        return {
            "yontem": "hatali_gorsel",
            "aci_derece": 0.0,
            "bgr": None,
            "png_bytes": None,
        }

    h, w = bgr.shape[:2]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 60, 160)

    # 1. Dörtgen kutu konturu varsa perspektif düzeltme (warp) uygula
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best_quad = None
    best_area = 0.0
    img_area = float(h * w)

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < img_area * 0.18:
            continue
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.03 * peri, True)
        if len(approx) == 4 and cv2.isContourConvex(approx) and area > best_area:
            best_area = area
            best_quad = approx.reshape(4, 2).astype(np.float32)

    if best_quad is not None:
        rect = _order_points(best_quad)
        tl, tr, br, bl = rect
        width_a = np.linalg.norm(br - bl)
        width_b = np.linalg.norm(tr - tl)
        max_w = max(int(max(width_a, width_b)), 50)

        height_a = np.linalg.norm(tr - br)
        height_b = np.linalg.norm(tl - bl)
        max_h = max(int(max(height_a, height_b)), 50)

        dst = np.array(
            [[0, 0], [max_w - 1, 0], [max_w - 1, max_h - 1], [0, max_h - 1]],
            dtype=np.float32,
        )
        matrix = cv2.getPerspectiveTransform(rect, dst)
        warped = cv2.warpPerspective(bgr, matrix, (max_w, max_h))
        return {
            "yontem": "perspektif_warp",
            "aci_derece": 0.0,
            "bgr": warped,
            "png_bytes": _bgr_to_png(warped),
        }

    # 2. Dörtgen bulunamazsa minAreaRect ile eğiklik (deskew) düzelt
    coords = np.column_stack(np.where(edges > 0))
    angle = 0.0
    if len(coords) > 200:
        rect = cv2.minAreaRect(coords[:, ::-1].astype(np.float32))
        raw_angle = float(rect[-1])
        if raw_angle < -45:
            raw_angle += 90.0
        elif raw_angle > 45:
            raw_angle -= 90.0
        if abs(raw_angle) <= 25.0:
            angle = raw_angle

    if abs(angle) >= 1.0:
        center = (w / 2.0, h / 2.0)
        rot_mat = cv2.getRotationMatrix2D(center, angle, 1.0)
        rotated = cv2.warpAffine(
            bgr,
            rot_mat,
            (w, h),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REPLICATE,
        )
        return {
            "yontem": "deskew_rotate",
            "aci_derece": round(angle, 2),
            "bgr": rotated,
            "png_bytes": _bgr_to_png(rotated),
        }

    return {
        "yontem": "orijinal",
        "aci_derece": 0.0,
        "bgr": bgr,
        "png_bytes": _bgr_to_png(bgr),
    }


def arka_plan_maskele_ve_kirp(img_bytes: bytes) -> dict[str, Any]:
    deskew = egiklik_ve_perspektif_duzelt(img_bytes)
    bgr = deskew.get("bgr")
    if bgr is None:
        return {
            "yontem": "hatali_gorsel",
            "duzeltme_yontemi": deskew.get("yontem", "hatali_gorsel"),
            "aci_derece": 0.0,
            "kutu_orani": 0.0,
            "mask": None,
            "cropped_bgr": None,
            "cropped_png": None,
            "duzeltilmis_png": None,
        }

    h, w = bgr.shape[:2]
    # GrabCut hızı için makul boyuta ölçekle
    scale = min(1.0, 480.0 / max(h, w))
    if scale < 1.0:
        small = cv2.resize(
            bgr, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA
        )
    else:
        small = bgr.copy()

    sh, sw = small.shape[:2]
    pad_x = max(2, int(sw * 0.06))
    pad_y = max(2, int(sh * 0.06))
    rect = (pad_x, pad_y, max(10, sw - 2 * pad_x), max(10, sh - 2 * pad_y))

    mask_small = np.zeros((sh, sw), np.uint8)
    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)

    yontem = "grabcut"
    try:
        cv2.grabCut(small, mask_small, rect, bgd_model, fgd_model, 4, cv2.GC_INIT_WITH_RECT)
        fg_small = np.where(
            (mask_small == cv2.GC_FGD) | (mask_small == cv2.GC_PR_FGD), 255, 0
        ).astype(np.uint8)
    except Exception:
        yontem = "rect_fallback"
        fg_small = np.zeros((sh, sw), dtype=np.uint8)
        fg_small[pad_y : sh - pad_y, pad_x : sw - pad_x] = 255

    # Ön plan çok küçük veya çok büyük kaçarsa güvenli dikdörtgen maskeye dön
    fg_ratio = float(np.mean(fg_small > 0))
    if fg_ratio < 0.12 or fg_ratio > 0.98:
        yontem = "rect_fallback"
        fg_small = np.zeros((sh, sw), dtype=np.uint8)
        fg_small[pad_y : sh - pad_y, pad_x : sw - pad_x] = 255
        fg_ratio = float(np.mean(fg_small > 0))

    mask_full = cv2.resize(fg_small, (w, h), interpolation=cv2.INTER_NEAREST)
    ys, xs = np.where(mask_full > 0)
    if len(xs) > 0 and len(ys) > 0:
        x1, x2 = int(xs.min()), int(xs.max()) + 1
        y1, y2 = int(ys.min()), int(ys.max()) + 1
        cropped_bgr = bgr[y1:y2, x1:x2].copy()
        cropped_mask = mask_full[y1:y2, x1:x2].copy()
    else:
        cropped_bgr = bgr.copy()
        cropped_mask = np.full((h, w), 255, dtype=np.uint8)

    return {
        "yontem": yontem,
        "duzeltme_yontemi": deskew.get("yontem", "orijinal"),
        "aci_derece": deskew.get("aci_derece", 0.0),
        "kutu_orani": round(fg_ratio, 3),
        "mask": cropped_mask,
        "cropped_bgr": cropped_bgr,
        "cropped_png": _bgr_to_png(cropped_bgr),
        "duzeltilmis_png": deskew.get("png_bytes"),
    }
