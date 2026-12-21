from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np

_YOLO_MODEL = None


def _load_yolo_model(model_path: Path):
    global _YOLO_MODEL
    if _YOLO_MODEL is not None:
        return _YOLO_MODEL
    if not model_path.exists():
        return None
    try:
        from ultralytics import YOLO  # type: ignore

        _YOLO_MODEL = YOLO(str(model_path))
        return _YOLO_MODEL
    except Exception:
        return None


def _bytes_to_bgr(img_bytes: bytes) -> np.ndarray | None:
    arr = np.frombuffer(img_bytes, dtype=np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


def bolge_tespit_yolo(
    img_bytes: bytes,
    model_path: str | Path = "cv/models/yolo_ilac.pt",
) -> dict[str, Any]:
    bgr = _bytes_to_bgr(img_bytes)
    if bgr is None:
        return {"motor": "hatali_gorsel", "tespitler": []}

    h, w = bgr.shape[:2]
    model = _load_yolo_model(Path(model_path))
    tespitler: list[dict[str, Any]] = []

    if model is not None:
        try:
            sonuc = model.predict(bgr, verbose=False)[0]
            names = sonuc.names or {}
            for box in sonuc.boxes:
                cls_id = int(box.cls[0].item())
                conf = float(box.conf[0].item())
                x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
                tespitler.append(
                    {
                        "etiket": names.get(cls_id, f"sinif_{cls_id}"),
                        "guven": round(conf, 3),
                        "bbox": [x1, y1, x2, y2],
                    }
                )
            return {"motor": "yolo", "tespitler": tespitler}
        except Exception:
            pass

    # Model yoksa temel ön-kutu ROI döndür (uygulama akışı bozulmaz)
    margin_x, margin_y = int(w * 0.05), int(h * 0.05)
    tespitler.append(
        {
            "etiket": "kutu_adayi",
            "guven": 0.5,
            "bbox": [margin_x, margin_y, w - margin_x, h - margin_y],
        }
    )
    return {"motor": "fallback_roi", "tespitler": tespitler}


def embedding_cikar(img_bytes: bytes) -> np.ndarray:
    bgr = _bytes_to_bgr(img_bytes)
    if bgr is None:
        return np.zeros(96, dtype=np.float32)

    resized = cv2.resize(bgr, (128, 128), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV)
    hist_h = cv2.calcHist([hsv], [0], None, [24], [0, 180]).flatten()
    hist_s = cv2.calcHist([hsv], [1], None, [16], [0, 256]).flatten()
    hist_v = cv2.calcHist([hsv], [2], None, [16], [0, 256]).flatten()

    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy)
    edge_hist, _ = np.histogram(mag, bins=40, range=(0, 255))

    vec = np.concatenate([hist_h, hist_s, hist_v, edge_hist.astype(np.float32)]).astype(
        np.float32
    )
    norm = float(np.linalg.norm(vec))
    if norm > 0:
        vec /= norm
    return vec


def benzer_ilaclari_bul(
    img_bytes: bytes,
    images_dir: str | Path = "images",
    index_dir: str | Path = "data/embeddings",
    top_k: int = 3,
) -> list[dict[str, Any]]:
    img_root = Path(images_dir)
    if not img_root.exists():
        return []

    aday_dosyalar = [
        p
        for p in sorted(img_root.iterdir())
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
    ]
    if not aday_dosyalar:
        return []

    query_vec = embedding_cikar(img_bytes)
    isimler: list[str] = []
    matris: list[np.ndarray] = []

    for p in aday_dosyalar:
        isimler.append(p.stem.replace("_", " "))
        matris.append(embedding_cikar(p.read_bytes()))

    emb_matrix = np.vstack(matris).astype(np.float32)

    # Vektörleri cache'e yaz (isteğe bağlı inceleme/genişletme için)
    idx_root = Path(index_dir)
    idx_root.mkdir(parents=True, exist_ok=True)
    np.save(idx_root / "ilac_embeddings.npy", emb_matrix)
    (idx_root / "ilac_labels.json").write_text(
        json.dumps(isimler, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    try:
        import faiss  # type: ignore

        dim = emb_matrix.shape[1]
        index = faiss.IndexFlatIP(dim)
        index.add(emb_matrix)
        scores, idxs = index.search(query_vec.reshape(1, -1), min(top_k, len(isimler)))
        sonuclar = []
        for skor, idx in zip(scores[0], idxs[0]):
            if idx >= 0:
                sonuclar.append(
                    {"ilac": isimler[idx], "benzerlik": round(float(skor), 3), "motor": "faiss"}
                )
        return sonuclar
    except Exception:
        scores = emb_matrix @ query_vec
        order = np.argsort(-scores)[:top_k]
        return [
            {"ilac": isimler[i], "benzerlik": round(float(scores[i]), 3), "motor": "cosine"}
            for i in order
        ]


def form_siniflandir(img_bytes: bytes, gemini_veri: dict[str, Any] | None = None) -> dict[str, Any]:
    bgr = _bytes_to_bgr(img_bytes)
    if bgr is None:
        return {"form": "bilinmiyor", "kaynak": "hatali_gorsel", "en_boy_orani": 0.0}

    h, w = bgr.shape[:2]
    oran = h / max(w, 1)
    veri = gemini_veri or {}
    metin_ipucu = " ".join(
        str(veri.get(k) or "")
        for k in ("ad", "grup", "etken_madde", "aliases", "kullanim")
    ).lower()

    tup_kelimeler = ("krem", "pomad", "merhem", "jel", "tüp", "tup")
    sise_kelimeler = (
        "şampuan",
        "sampuan",
        "losyon",
        "solüsyon",
        "solusyon",
        "sprey",
        "nazal",
        "inhaler",
        "damla",
        "oftalmik",
        "göz",
        "şurup",
        "surup",
        "süspansiyon",
        "suspansiyon",
        "çözelti",
        "cozelti",
    )

    if any(k in metin_ipucu for k in tup_kelimeler):
        form_adi = "krem / tüp"
        kaynak = "metin+cv"
    elif any(k in metin_ipucu for k in sise_kelimeler):
        form_adi = "şişe / dikey kutu"
        kaynak = "metin+cv"
    elif oran >= 1.35:
        form_adi = "şişe / dikey kutu"
        kaynak = "en_boy_orani"
    else:
        form_adi = "tablet / kutu"
        kaynak = "en_boy_orani"

    return {
        "form": form_adi,
        "kaynak": kaynak,
        "en_boy_orani": round(oran, 2),
    }

