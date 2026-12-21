from __future__ import annotations

import re
from typing import Any

import cv2
import numpy as np
from rapidfuzz import fuzz

_EASYOCR_READER = None

DOZAJ_PATTERN = re.compile(
    r"(?:%\s*\d+(?:[.,]\d+)?|\b\d+(?:[.,]\d+)?\s*(?:%|mg|mcg|µg|g|ml|iu)\b)",
    flags=re.IGNORECASE,
)


def _normalize_dozaj(token: str) -> str:
    temiz = re.sub(r"\s+", "", token.lower().replace(",", "."))
    if temiz.startswith("%"):
        return temiz
    if temiz.endswith("%"):
        return "%" + temiz[:-1]
    return temiz


def _get_easyocr_reader():
    global _EASYOCR_READER
    if _EASYOCR_READER is not None:
        return _EASYOCR_READER
    try:
        import easyocr  # type: ignore

        _EASYOCR_READER = easyocr.Reader(["tr", "en"], gpu=False, verbose=False)
        return _EASYOCR_READER
    except Exception:
        return None


def on_isle_ocr(img_bytes: bytes) -> np.ndarray:
    arr = np.frombuffer(img_bytes, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        return np.zeros((100, 100), dtype=np.uint8)

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    return enhanced


def blur_skoru_hesapla(img_bytes: bytes) -> float:
    gray = on_isle_ocr(img_bytes)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def yerel_ocr_oku(img_bytes: bytes) -> dict[str, Any]:
    processed = on_isle_ocr(img_bytes)
    motor = "yok"
    satirlar: list[str] = []

    reader = _get_easyocr_reader()
    if reader is not None:
        motor = "easyocr"
        sonuclar = reader.readtext(processed)
        for item in sonuclar:
            if len(item) >= 2 and str(item[1]).strip():
                satirlar.append(str(item[1]).strip())
    else:
        try:
            import pytesseract  # type: ignore
            from PIL import Image

            motor = "tesseract"
            metin = pytesseract.image_to_string(Image.fromarray(processed), lang="tur+eng")
            satirlar = [s.strip() for s in metin.splitlines() if s.strip()]
        except Exception:
            motor = "devre_disi"

    tam_metin = " ".join(satirlar)
    dozajlar = sorted({_normalize_dozaj(m) for m in DOZAJ_PATTERN.findall(tam_metin)})

    return {
        "motor": motor,
        "metin": tam_metin,
        "satirlar": satirlar,
        "dozajlar": dozajlar,
        "bulaniklik_varyansi": round(blur_skoru_hesapla(img_bytes), 2),
    }


def capraz_dogrula(ocr_sonuc: dict[str, Any], gemini_veri: dict[str, Any]) -> dict[str, Any]:
    ocr_metin = (ocr_sonuc.get("metin") or "").lower()
    ocr_dozajlar = {_normalize_dozaj(d) for d in (ocr_sonuc.get("dozajlar") or [])}
    blur_var = float(ocr_sonuc.get("bulaniklik_varyansi") or 0.0)

    ad = (gemini_veri.get("ad") or "").strip().lower()
    etken = (gemini_veri.get("etken_madde") or "").strip().lower()
    aliases = [a.strip().lower() for a in (gemini_veri.get("aliases") or "").split(",") if a.strip()]

    uyarilar: list[str] = []
    notlar: list[str] = []
    skor = 50.0

    if blur_var < 60:
        uyarilar.append(f"Görüntü bulanık olabilir (Laplacian skoru: {blur_var:.1f}).")
        skor -= 10
    else:
        notlar.append(f"Keskinlik yeterli (Laplacian skoru: {blur_var:.1f}).")

    if not ocr_metin.strip():
        uyarilar.append("Yerel OCR kutudan metin okuyamadı; doğrulama kısmi kaldı.")
        return {
            "guven_skoru": max(0, min(100, round(skor))),
            "motor": ocr_sonuc.get("motor", "yok"),
            "ocr_dozajlar": sorted(ocr_dozajlar),
            "uyarilar": uyarilar,
            "notlar": notlar,
            "celiski_var": False,
        }

    aday_isimler = [x for x in [ad, etken, *aliases] if x]
    en_iyi_oran = max(
        (fuzz.partial_ratio(isim, ocr_metin) for isim in aday_isimler),
        default=0.0,
    )

    if en_iyi_oran >= 75:
        skor += 30
        notlar.append(f"İlaç adı/etken madde OCR ile uyumlu (benzerlik: %{en_iyi_oran:.0f}).")
    elif en_iyi_oran >= 50:
        skor += 10
        uyarilar.append(f"İlaç adı OCR ile kısmen uyuşuyor (benzerlik: %{en_iyi_oran:.0f}).")
    else:
        skor -= 25
        uyarilar.append(
            f"İlaç adı uyuşmazlığı: Gemini '{ad or '-'}' dedi, OCR metninde güçlü eşleşme yok (%{en_iyi_oran:.0f})."
        )

    gemini_birlesik = f"{ad} {etken} {gemini_veri.get('kullanim', '')}".lower()
    gemini_dozajlar = {_normalize_dozaj(m) for m in DOZAJ_PATTERN.findall(gemini_birlesik)}

    if ocr_dozajlar and gemini_dozajlar:
        if ocr_dozajlar & gemini_dozajlar:
            skor += 20
            notlar.append(f"Dozaj doğrulandı: {', '.join(sorted(ocr_dozajlar & gemini_dozajlar))}.")
        else:
            skor -= 30
            uyarilar.append(
                f"Dozaj çelişkisi! OCR: {', '.join(sorted(ocr_dozajlar))} | Gemini: {', '.join(sorted(gemini_dozajlar))}."
            )
    elif ocr_dozajlar:
        skor += 10
        notlar.append(f"OCR dozaj tespit etti: {', '.join(sorted(ocr_dozajlar))}.")

    celiski_var = any("çelişki" in u.lower() or "uyuşmazlığı" in u.lower() for u in uyarilar)

    return {
        "guven_skoru": max(0, min(100, round(skor))),
        "motor": ocr_sonuc.get("motor", "yok"),
        "ocr_dozajlar": sorted(ocr_dozajlar),
        "uyarilar": uyarilar,
        "notlar": notlar,
        "celiski_var": celiski_var,
    }
