from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from cv.geometry_mask import arka_plan_maskele_ve_kirp


def _maske_girinti_orani(roi_mask: np.ndarray) -> float:
    mask_u8 = (roi_mask.astype(np.uint8)) * 255
    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return 0.0

    cnt = max(contours, key=cv2.contourArea)
    area = float(cv2.contourArea(cnt))
    if area < 100.0:
        return 0.0

    hull = cv2.convexHull(cnt)
    hull_area = float(cv2.contourArea(hull))
    if hull_area <= 1e-6:
        return 0.0

    solidity_deficit = max(0.0, (hull_area - area) / hull_area)

    # Üst/yan kapak açılması veya çentik için dış kontur-kutu farkı
    x, y, w, h = cv2.boundingRect(cnt)
    rect_area = float(max(1, w * h))
    rect_deficit = max(0.0, (rect_area - area) / rect_area) * 0.5

    return float(np.clip(solidity_deficit * 1.4 + rect_deficit, 0.0, 1.0))


def ambalaj_anomali_analiz(img_bytes: bytes) -> dict[str, Any]:
    arr = np.frombuffer(img_bytes, dtype=np.uint8)
    orig_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if orig_bgr is None:
        return {
            "anomali_skoru": 0,
            "durum": "hatali_gorsel",
            "uyarilar": ["Görsel okunamadı."],
            "metrikler": {},
            "heatmap_png": None,
            "kirpilmis_png": None,
            "maske_yontemi": "yok",
            "duzeltme_yontemi": "yok",
            "aci_derece": 0.0,
        }

    mask_paket = arka_plan_maskele_ve_kirp(img_bytes)
    bgr = mask_paket.get("cropped_bgr")
    mask_raw = mask_paket.get("mask")
    if bgr is None:
        bgr = orig_bgr

    h, w = bgr.shape[:2]
    resized = cv2.resize(bgr, (384, 384), interpolation=cv2.INTER_AREA)

    if mask_raw is not None and mask_raw.size > 0:
        roi_mask = cv2.resize(mask_raw, (384, 384), interpolation=cv2.INTER_NEAREST) > 0
    else:
        roi_mask = np.ones((384, 384), dtype=bool)

    if float(np.mean(roi_mask)) < 0.05:
        roi_mask = np.ones((384, 384), dtype=bool)

    hsv = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV).astype(np.float32)
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY).astype(np.float32)

    sat = hsv[:, :, 1]
    val = hsv[:, :, 2]
    edges = (cv2.Canny(gray.astype(np.uint8), 80, 190).astype(np.float32) / 255.0) * roi_mask

    # Açık/beyaz zeminli kutularda düşük doygunluğu tek başına "renk solması" sayma
    dusuk_sat_mask = roi_mask & (sat < 25.0)
    beyaz_soluk_mask = dusuk_sat_mask & (val > 175.0)
    gercek_soluk_mask = dusuk_sat_mask & (~beyaz_soluk_mask)

    dusuk_doygunluk_orani = float(np.mean(gercek_soluk_mask[roi_mask]))
    beyaz_zemin_orani = float(np.mean(beyaz_soluk_mask[roi_mask]))
    parlama_orani = float(np.mean(val[roi_mask] > 245.0))
    golge_orani = float(np.mean(val[roi_mask] < 28.0))
    kenar_yogunlugu = float(np.mean(edges[roi_mask]))

    # Kutu maskesi içindeki dış kenar bandı (güvenlik bandı/yırtık/kapak kontrolü)
    eroded = cv2.erode(roi_mask.astype(np.uint8), np.ones((25, 25), np.uint8), iterations=1) > 0
    border_band = roi_mask & (~eroded)
    if np.any(border_band):
        cerceve_kenar_orani = float(np.mean(edges[border_band]))
    else:
        cerceve_kenar_orani = kenar_yogunlugu

    girinti_orani = _maske_girinti_orani(roi_mask)

    # Üst/yan çentik bölgelerini ısı haritasında da görünür kıl
    hull_mask = np.zeros((384, 384), dtype=np.uint8)
    mask_u8 = (roi_mask.astype(np.uint8)) * 255
    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        cnt = max(contours, key=cv2.contourArea)
        hull = cv2.convexHull(cnt)
        cv2.fillConvexPoly(hull_mask, hull, 1)
    notch_map = np.clip((hull_mask.astype(np.float32) - roi_mask.astype(np.float32)), 0.0, 1.0)

    sat_risk = np.clip((35.0 - sat) / 35.0, 0.0, 1.0) * (~(val > 175.0))
    light_risk = np.maximum(
        np.clip((val - 235.0) / 20.0, 0.0, 1.0),
        np.clip((35.0 - val) / 35.0, 0.0, 1.0),
    )
    risk_map = (
        0.40 * edges
        + 0.22 * light_risk
        + 0.18 * sat_risk
        + 0.35 * notch_map
    ) * np.maximum(roi_mask.astype(np.float32), notch_map)
    risk_map = cv2.GaussianBlur(risk_map.astype(np.float32), (21, 21), 0)
    risk_norm = np.clip(risk_map / (float(risk_map.max()) + 1e-6), 0.0, 1.0)

    heatmap_u8 = (risk_norm * 255).astype(np.uint8)
    heatmap_color = cv2.applyColorMap(heatmap_u8, cv2.COLORMAP_JET)
    overlay = cv2.addWeighted(resized, 0.62, heatmap_color, 0.38, 0)
    vis_mask = roi_mask | (notch_map > 0.2)
    overlay[~vis_mask] = (resized[~vis_mask] * 0.35).astype(np.uint8)
    overlay_orig_size = cv2.resize(overlay, (w, h), interpolation=cv2.INTER_LINEAR)
    ok, png_buf = cv2.imencode(".png", overlay_orig_size)
    heatmap_png = png_buf.tobytes() if ok else None

    skor = (
        min(dusuk_doygunluk_orani * 80.0, 15.0)
        + min((parlama_orani + golge_orani) * 150.0, 20.0)
        + min(kenar_yogunlugu * 320.0, 25.0)
        + min(cerceve_kenar_orani * 280.0, 22.0)
        + min(girinti_orani * 75.0, 25.0)
    )
    anomali_skoru = int(round(max(0.0, min(100.0, skor))))

    uyarilar: list[str] = []
    if dusuk_doygunluk_orani > 0.45:
        uyarilar.append(f"Renk solması riski yüksek (düşük doygunluk: %{dusuk_doygunluk_orani * 100:.1f}).")
    if parlama_orani > 0.08:
        uyarilar.append(f"Kutu üzerinde yoğun parlama/yansıma var (%{parlama_orani * 100:.1f}).")
    if golge_orani > 0.12:
        uyarilar.append(f"Koyu leke veya ağır gölge tespit edildi (%{golge_orani * 100:.1f}).")
    if kenar_yogunlugu > 0.095:
        uyarilar.append(f"Yüzeyde yırtık/ezilme/aşırı doku gürültüsü olabilir (%{kenar_yogunlugu * 100:.1f}).")
    if cerceve_kenar_orani > 0.12:
        uyarilar.append("Kutu kenar/güvenlik bandı bölgesinde bozulma veya açılma şüphesi.")
    if girinti_orani > 0.12:
        uyarilar.append(f"Kutu dış formunda çentik/açık kapak veya deformasyon tespit edildi (%{girinti_orani * 100:.1f}).")

    if anomali_skoru >= 65:
        durum = "yuksek_anomali"
    elif anomali_skoru >= 35:
        durum = "orta_anomali"
    else:
        durum = "normal"

    return {
        "anomali_skoru": anomali_skoru,
        "durum": durum,
        "uyarilar": uyarilar,
        "metrikler": {
            "dusuk_doygunluk_orani": round(dusuk_doygunluk_orani, 3),
            "beyaz_zemin_orani": round(beyaz_zemin_orani, 3),
            "parlama_orani": round(parlama_orani, 3),
            "golge_orani": round(golge_orani, 3),
            "kenar_yogunlugu": round(kenar_yogunlugu, 3),
            "cerceve_kenar_orani": round(cerceve_kenar_orani, 3),
            "girinti_orani": round(girinti_orani, 3),
            "kutu_maske_orani": mask_paket.get("kutu_orani", 0.0),
        },
        "heatmap_png": heatmap_png,
        "kirpilmis_png": mask_paket.get("cropped_png"),
        "maske_yontemi": mask_paket.get("yontem", "rect_fallback"),
        "duzeltme_yontemi": mask_paket.get("duzeltme_yontemi", "orijinal"),
        "aci_derece": mask_paket.get("aci_derece", 0.0),
    }
