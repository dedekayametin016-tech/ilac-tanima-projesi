import json
import re
import unicodedata
from difflib import get_close_matches
from pathlib import Path

import cv2
import easyocr
import numpy as np
import streamlit as st
from google import genai
from google.genai import types

DB_PATH = Path("data/ilac_bilgi.json")
IMAGES_DIR = Path("images")

st.set_page_config(page_title="İlaç Tanıma Asistanı", page_icon="💊", layout="wide")


def metin_normalize(text: str) -> str:
    text = text.lower().strip()
    text = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


@st.cache_resource
def load_reader():
    return easyocr.Reader(["en", "tr"], gpu=False)


def load_db() -> dict:
    if not DB_PATH.exists():
        DB_PATH.parent.mkdir(parents=True, exist_ok=True)
        DB_PATH.write_text("{}", encoding="utf-8")
    with open(DB_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def save_db(db: dict) -> None:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(DB_PATH, "w", encoding="utf-8") as f:
        json.dump(db, f, ensure_ascii=False, indent=2)


def goruntu_hazirla(bgr_img: np.ndarray):
    h, w = bgr_img.shape[:2]
    max_side = 1200
    if max(h, w) > max_side:
        scale = max_side / max(h, w)
        bgr_img = cv2.resize(
            bgr_img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA
        )

    gray = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    return bgr_img, enhanced


def ilac_eslestir(okunan_norm: str, db: dict):
    # 1. Önce anahtar isim
    for anahtar, bilgi in db.items():
        anahtar_norm = metin_normalize(anahtar)
        if anahtar_norm and re.search(rf"\b{re.escape(anahtar_norm)}\b", okunan_norm):
            return anahtar, bilgi, "tam_isim"

    # 2. Sonra aliases
    for anahtar, bilgi in db.items():
        aliases_norm = [metin_normalize(a) for a in bilgi.get("aliases", [])]
        if any(a and re.search(rf"\b{re.escape(a)}\b", okunan_norm) for a in aliases_norm):
            return anahtar, bilgi, "alias"

    # 3. Yakın aday önerisi
    aday_isimler = [metin_normalize(k) for k in db.keys()]
    oneriler = []
    for kelime in okunan_norm.split():
        oneriler.extend(get_close_matches(kelime, aday_isimler, n=2, cutoff=0.75))
    return None, list(dict.fromkeys(oneriler)), "oneri"


db = load_db()
reader = load_reader()

with st.sidebar:
    st.header("⚙️ Yapay Zeka Ayarı")
    gemini_api_key = st.text_input(
        "Gemini API Key",
        type="password",
        help="Kopyaladığın API anahtarını buraya yapıştır.",
    )
    gemini_model = st.selectbox(
        "Gemini Modeli",
        options=[
            "gemini-3.5-flash-lite",
            "gemini-2.5-flash-lite",
            "gemini-2.5-flash",
        ],
        index=0,
        help="Hesabında 404 çıkarsa diğer seçeneği deneyebilirsin.",
    )

st.title("💊 İlaç Tanıma ve Hafıza Arayüzü")
st.caption("Eğitim amaçlı prototiptir; kesin bilgi için prospektüs, eczacı veya hekime danışın.")

sekme1, sekme2, sekme3 = st.tabs(["📷 Fotoğraftan Tanı", "📚 İlaç Rehberi", "➕ Yeni İlaç Ekle"])

with sekme1:
    col_sol, col_sag = st.columns([1, 1])
    with col_sol:
        yuklenen = st.file_uploader(
            "İlaç kutusu fotoğrafı yükle", type=["jpg", "jpeg", "png", "webp"]
        )
        min_skor = st.slider("Minimum OCR güven skoru", 0.10, 0.80, 0.25, 0.05)

    if yuklenen is not None:
        file_bytes = np.asarray(bytearray(yuklenen.read()), dtype=np.uint8)
        orig = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        orig_proc, proc = goruntu_hazirla(orig)

        with st.spinner("OCR ile kutu okunuyor..."):
            results = reader.readtext(proc, detail=1)

        vis = orig_proc.copy()
        parcalar, skorlar = [], []
        for box, metin, skor in results:
            if skor < min_skor:
                continue
            pts = np.array(box, dtype=np.int32)
            cv2.polylines(vis, [pts], isClosed=True, color=(0, 220, 0), thickness=2)
            parcalar.append(metin)
            skorlar.append(skor)

        okunan_raw = re.sub(r"\s+", " ", " ".join(parcalar)).strip()
        okunan_norm = metin_normalize(okunan_raw)
        ort_skor = (sum(skorlar) / len(skorlar)) if skorlar else 0.0

        with col_sol:
            st.image(
                cv2.cvtColor(vis, cv2.COLOR_BGR2RGB),
                caption="OCR Kutuları",
                use_container_width=True,
            )

        with col_sag:
            st.metric("Ort. OCR Skoru", f"{ort_skor:.2f}", delta=f"{len(skorlar)} kutu")
            st.write("**Okunan metin:**", okunan_raw if okunan_raw else "(metin okunamadı)")

            eslesen_ad, sonuc, mod = ilac_eslestir(okunan_norm, db)
            if eslesen_ad:
                st.success(f"Eşleşen ilaç: **{eslesen_ad.upper()}** ({mod})")
                st.write("**Grup:**", sonuc.get("grup", "-"))
                st.write("**Etken madde:**", sonuc.get("etken_madde", "-"))
                st.write("**Kullanım:**", sonuc.get("kullanim", "-"))
                st.write("**Yan etkiler:**")
                for y in sonuc.get("yan_etkiler", []):
                    st.write(f"- {y}")
            else:
                st.warning("Hafızadaki ilaçlarla tam eşleşmedi.")
                if sonuc:
                    st.info("En yakın adaylar: " + ", ".join(sonuc))

with sekme2:
    gruplar = sorted({v.get("grup", "Diğer") for v in db.values()})
    secili_grup = st.selectbox("Grup filtrele", ["Tümü"] + gruplar)
    arama = st.text_input("İlaç adı veya etken madde ara").strip().lower()

    filtrelenmis = []
    for ad, bilgi in sorted(db.items()):
        if secili_grup != "Tümü" and bilgi.get("grup") != secili_grup:
            continue
        metin_ara = f"{ad} {bilgi.get('etken_madde', '')} {' '.join(bilgi.get('aliases', []))}".lower()
        if arama and arama not in metin_ara:
            continue
        filtrelenmis.append((ad, bilgi))

    st.write(f"Gösterilen kayıt: **{len(filtrelenmis)} / {len(db)}**")
    for ad, bilgi in filtrelenmis:
        with st.expander(f"{ad.upper()} — {bilgi.get('grup', '-')}"):
            st.write("**Etken madde:**", bilgi.get("etken_madde", "-"))
            st.write("**Kullanım:**", bilgi.get("kullanim", "-"))
            st.write("**Aliases:**", ", ".join(bilgi.get("aliases", [])) or "-")
            st.write("**Yan etkiler:**")
            for y in bilgi.get("yan_etkiler", []):
                st.write(f"- {y}")
            gorsel_aday = IMAGES_DIR / f"{ad.replace(' ', '_')}.jpg"
            if gorsel_aday.exists():
                st.image(str(gorsel_aday), width=260)

with sekme3:
    st.write("Sadece kutu fotoğrafını yükle; yapay zeka ilacı inceleyip alanları otomatik doldursun.")
    oto_foto = st.file_uploader(
        "Kutu fotoğrafı yükle",
        type=["jpg", "jpeg", "png", "webp"],
        key="oto_foto_yukle",
    )

    if oto_foto is not None:
        st.image(oto_foto, width=260, caption="Yüklenen fotoğraf")

    if st.button("✨ Fotoğraftan Otomatik Doldur"):
        if oto_foto is None:
            st.warning("Önce bir fotoğraf yükle.")
        elif not gemini_api_key:
            st.error("Sol menüdeki 'Gemini API Key' alanına anahtarını girmelisin.")
        else:
            with st.spinner("Yapay zeka fotoğrafı inceliyor..."):
                try:
                    client = genai.Client(api_key=gemini_api_key.strip())
                    img_bytes = oto_foto.getvalue()
                    mime_type = oto_foto.type or "image/jpeg"

                    prompt = (
                        "Bu bir ilaç kutusu fotoğrafıdır. Kutuyu incele ve Türkiye'deki tıbbi bilgilere göre "
                        "SADECE aşağıdaki JSON formatında yanıt ver (başka açıklama yazma):\n"
                        "{\n"
                        '  "ad": "ilacin kisa adi, kucuk harf",\n'
                        '  "grup": "ilacin grubu",\n'
                        '  "etken_madde": "etken madde adi",\n'
                        '  "aliases": "virgulle ayrilmis alternatif yazimlar veya etken madde",\n'
                        '  "kullanim": "kisa kullanim alani",\n'
                        '  "yan_etkiler": "her satira bir tane olacak sekilde yaygin yan etkiler"\n'
                        "}"
                    )

                    response = client.models.generate_content(
                        model=gemini_model,
                        contents=[
                            types.Part.from_bytes(data=img_bytes, mime_type=mime_type),
                            prompt,
                        ],
                    )

                    raw_text = (response.text or "").strip()
                    raw_text = re.sub(
                        r"^```(?:json)?\s*|\s*```$", "", raw_text, flags=re.IGNORECASE
                    ).strip()
                    veri = json.loads(raw_text)

                    st.session_state["form_ad"] = veri.get("ad", "")
                    st.session_state["form_grup"] = veri.get("grup", "")
                    st.session_state["form_etken"] = veri.get("etken_madde", "")
                    st.session_state["form_aliases"] = veri.get("aliases", "")
                    st.session_state["form_kullanim"] = veri.get("kullanim", "")
                    st.session_state["form_yan_etki"] = veri.get("yan_etkiler", "")
                    st.success("Bilgiler otomatik dolduruldu! Aşağıdan kontrol edip kaydedebilirsin.")
                except Exception as e:
                    st.error(f"Otomatik okuma sırasında hata oluştu: {e}")

    with st.form("yeni_ilac_formu"):
        ad_girdi = (
            st.text_input("İlaç adı (ör. majezik)", value=st.session_state.get("form_ad", ""))
            .strip()
            .lower()
        )
        grup_girdi = st.text_input("Grup", value=st.session_state.get("form_grup", "")).strip()
        etken_girdi = st.text_input(
            "Etken madde", value=st.session_state.get("form_etken", "")
        ).strip()
        aliases_girdi = st.text_input(
            "Takma adlar (virgülle ayır)", value=st.session_state.get("form_aliases", "")
        ).strip()
        kullanim_girdi = st.text_area(
            "Kullanım alanı", value=st.session_state.get("form_kullanim", "")
        ).strip()
        yan_etki_girdi = st.text_area(
            "Yan etkiler (her satıra bir tane)", value=st.session_state.get("form_yan_etki", "")
        ).strip()

        kaydet = st.form_submit_button("Hafızaya Kaydet")

    if kaydet:
        if not ad_girdi:
            st.error("İlaç adı boş olamaz.")
        else:
            aliases_list = [a.strip() for a in aliases_girdi.split(",") if a.strip()]
            yan_etki_list = [y.strip() for y in yan_etki_girdi.splitlines() if y.strip()]

            db[ad_girdi] = {
                "grup": grup_girdi or "Diğer",
                "etken_madde": etken_girdi or "-",
                "kullanim": kullanim_girdi or "-",
                "yan_etkiler": yan_etki_list,
                "aliases": aliases_list,
            }
            save_db(db)

            if oto_foto is not None:
                IMAGES_DIR.mkdir(parents=True, exist_ok=True)
                uzanti = Path(oto_foto.name).suffix.lower() or ".jpg"
                hedef = IMAGES_DIR / f"{ad_girdi.replace(' ', '_')}{uzanti}"
                hedef.write_bytes(oto_foto.getvalue())

            st.success(f"**{ad_girdi.upper()}** hafızaya kaydedildi!")

