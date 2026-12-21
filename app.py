import json
import os
import re
from collections import defaultdict
from pathlib import Path

import streamlit as st
from google import genai
from google.genai import types

from cv.anomaly import ambalaj_anomali_analiz
from cv.geometry_mask import egiklik_ve_perspektif_duzelt
from cv.ocr_verify import capraz_dogrula, yerel_ocr_oku
from cv.vision_models import benzer_ilaclari_bul, bolge_tespit_yolo, form_siniflandir

DB_PATH = Path("data/ilac_bilgi.json")
IMAGES_DIR = Path("images")
YOLO_MODEL_PATH = Path("cv/models/yolo_ilac.pt")

st.set_page_config(page_title="Yeni İlaç Ekle", page_icon="💊", layout="wide")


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


def get_secret_key() -> str:
    env_key = (os.getenv("GEMINI_API_KEY") or "").strip()
    if env_key:
        return env_key
    try:
        return str(st.secrets.get("GEMINI_API_KEY", "")).strip()
    except Exception:
        return ""


def mevcut_grup_isimleri(db: dict) -> list[str]:
    harita = {}
    for bilgi in db.values():
        g = (bilgi.get("grup") or "Diğer").strip()
        anahtar = g.casefold()
        if anahtar not in harita:
            harita[anahtar] = g
    return sorted(harita.values(), key=lambda x: x.casefold())


def grup_eslestir(girilen_grup: str, db: dict) -> str:
    temiz = (girilen_grup or "Diğer").strip()
    for bilgi in db.values():
        mevcut = (bilgi.get("grup") or "").strip()
        if mevcut and mevcut.casefold() == temiz.casefold():
            return mevcut
    return temiz


def gruplari_duzenle(db: dict) -> dict:
    gruplar = defaultdict(list)
    grup_gorunen_ad = {}

    for ad, bilgi in sorted(db.items(), key=lambda x: x[0].lower()):
        ham_grup = (bilgi.get("grup") or "Diğer").strip()
        anahtar = ham_grup.casefold()
        if anahtar not in grup_gorunen_ad:
            grup_gorunen_ad[anahtar] = ham_grup
        gruplar[grup_gorunen_ad[anahtar]].append((ad, bilgi))

    return dict(sorted(gruplar.items(), key=lambda x: x[0].casefold()))


def gorsel_bul(ilac_adi: str):
    temiz = ilac_adi.replace(" ", "_")
    for uzanti in [".jpg", ".jpeg", ".png", ".webp"]:
        aday = IMAGES_DIR / f"{temiz}{uzanti}"
        if aday.exists():
            return str(aday)
    return None


db = load_db()
varsayilan_key = get_secret_key()
mevcut_gruplar = mevcut_grup_isimleri(db)

with st.sidebar:
    st.header("⚙️ Yapay Zeka Ayarı")
    gemini_api_key = st.text_input(
        "Gemini API Key",
        value=varsayilan_key,
        type="password",
        help="GEMINI_API_KEY ortam değişkeni varsa otomatik gelir.",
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
    st.divider()
    st.caption(f"Hafızadaki kayıt sayısı: **{len(db)}**")
    st.caption(
        "YOLO ağırlığı: "
        + ("Aktif" if YOLO_MODEL_PATH.exists() else "Yok (ROI fallback)")
    )

st.title("➕ Yeni İlaç Ekle")
st.caption(
    "Kutu fotoğrafını yükle; Gemini çıkarımının yanında yerel OCR doğrulama, "
    "CV benzerlik/form tahmini ve ambalaj anomali analizi çalışsın."
)

col_ekle, col_liste = st.columns([1.15, 1])

with col_ekle:
    oto_foto = st.file_uploader(
        "Kutu fotoğrafı yükle",
        type=["jpg", "jpeg", "png", "webp"],
        key="oto_foto_yukle",
    )

    if oto_foto is not None:
        st.image(oto_foto, width=260, caption="Yüklenen fotoğraf")

    if st.button("✨ Fotoğraftan Otomatik Doldur ve CV Analiz Et"):
        aktif_key = (gemini_api_key or varsayilan_key).strip()
        if oto_foto is None:
            st.warning("Önce bir fotoğraf yükle.")
        elif not aktif_key:
            st.error("GEMINI_API_KEY tanımlı değil; sol menüye yapıştır veya setx ile kaydet.")
        else:
            img_bytes = oto_foto.getvalue()
            mime_type = oto_foto.type or "image/jpeg"

            with st.spinner("Gemini, yerel OCR, CV modelleri ve anomali analizi çalışıyor..."):
                try:
                    client = genai.Client(api_key=aktif_key)
                    grup_ipucu = (
                        f"Mevcut gruplar: {', '.join(mevcut_gruplar)}. Uygun olanı AYNEN seç, "
                        "eğik çizgi (/) ile uzun birleşik grup yazma. "
                        if mevcut_gruplar
                        else "Kısa ve tek bir grup adı yaz (ör. Ağrı Kesici). "
                    )
                    prompt = (
                        "Bu bir ilaç kutusu fotoğrafıdır. Kutuyu incele ve Türkiye'deki tıbbi bilgilere göre "
                        f"{grup_ipucu}"
                        "SADECE aşağıdaki JSON formatında yanıt ver (başka açıklama yazma):\n"
                        "{\n"
                        '  "ad": "ilacin kisa adi, kucuk harf",\n'
                        '  "grup": "kisa tek grup adi",\n'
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

                    duzeltme = egiklik_ve_perspektif_duzelt(img_bytes)
                    ocr_girdi_bytes = duzeltme.get("png_bytes") or img_bytes
                    ocr_sonuc = yerel_ocr_oku(ocr_girdi_bytes)
                    dogrulama = capraz_dogrula(ocr_sonuc, veri)
                    yolo_sonuc = bolge_tespit_yolo(ocr_girdi_bytes, YOLO_MODEL_PATH)
                    benzerler = benzer_ilaclari_bul(ocr_girdi_bytes, IMAGES_DIR)
                    form_sonuc = form_siniflandir(ocr_girdi_bytes, veri)
                    anomali_sonuc = ambalaj_anomali_analiz(img_bytes)

                    st.session_state["form_ad"] = veri.get("ad", "")
                    st.session_state["form_grup"] = veri.get("grup", "")
                    st.session_state["form_etken"] = veri.get("etken_madde", "")
                    st.session_state["form_aliases"] = veri.get("aliases", "")
                    st.session_state["form_kullanim"] = veri.get("kullanim", "")
                    st.session_state["form_yan_etki"] = veri.get("yan_etkiler", "")

                    st.session_state["cv_rapor"] = {
                        "ocr": ocr_sonuc,
                        "dogrulama": dogrulama,
                        "yolo": yolo_sonuc,
                        "benzerler": benzerler,
                        "form": form_sonuc,
                        "anomali": {
                            k: v for k, v in anomali_sonuc.items() if k != "heatmap_png"
                        },
                        "heatmap_png": anomali_sonuc.get("heatmap_png"),
                        "kirpilmis_png": anomali_sonuc.get("kirpilmis_png"),
                    }
                    st.success("Analiz tamamlandı! Aşağıdaki CV raporunu ve formu kontrol edebilirsin.")
                except Exception as e:
                    st.error(f"Otomatik okuma/analiz sırasında hata oluştu: {e}")

    cv_rapor = st.session_state.get("cv_rapor")
    if cv_rapor:
        dogr = cv_rapor["dogrulama"]
        anom = cv_rapor["anomali"]

        with st.expander("🔬 Görüntü İşleme & Çapraz Doğrulama Raporu", expanded=True):
            m1, m2, m3 = st.columns(3)
            m1.metric("OCR Güven Skoru", f"{dogr['guven_skoru']}/100")
            m2.metric("Form Tahmini", cv_rapor["form"].get("form", "-"))
            m3.metric("Anomali Skoru", f"{anom.get('anomali_skoru', 0)}/100")

            if dogr.get("celiski_var"):
                st.error(
                    "Çelişki tespit edildi! " + " | ".join(dogr.get("uyarilar", []))
                )
            elif dogr.get("uyarilar"):
                st.warning(" | ".join(dogr["uyarilar"]))

            for n in dogr.get("notlar", []):
                st.caption(f"• {n}")

            st.caption(
                f"OCR Motoru: `{dogr.get('motor')}` | Tespit edilen dozajlar: "
                f"`{', '.join(dogr.get('ocr_dozajlar') or ['-'])}`"
            )

            yolo_tespit = cv_rapor["yolo"].get("tespitler", [])
            st.caption(
                f"Bölge tespiti ({cv_rapor['yolo'].get('motor')}): {len(yolo_tespit)} bölge"
            )

            if cv_rapor.get("benzerler"):
                ozet = ", ".join(
                    f"{b['ilac']} ({b['benzerlik']})" for b in cv_rapor["benzerler"]
                )
                st.caption(f"Görsel benzerlik adayları: {ozet}")

            for u in anom.get("uyarilar", []):
                st.warning(f"Ambalaj uyarısı: {u}")

            g1, g2 = st.columns(2)
            if cv_rapor.get("kirpilmis_png"):
                g1.image(
                    cv_rapor["kirpilmis_png"],
                    width=280,
                    caption=(
                        f"Düzeltilmiş & Kırpılmış Kutu "
                        f"({anom.get('duzeltme_yontemi')}, {anom.get('maske_yontemi')})"
                    ),
                )
            if cv_rapor.get("heatmap_png"):
                g2.image(
                    cv_rapor["heatmap_png"],
                    width=280,
                    caption="Maskeli Ambalaj Anomali Isı Haritası",
                )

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
            hedef_grup = grup_eslestir(grup_girdi, db)
            aliases_list = [a.strip() for a in aliases_girdi.split(",") if a.strip()]
            yan_etki_list = [y.strip() for y in yan_etki_girdi.splitlines() if y.strip()]

            db[ad_girdi] = {
                "grup": hedef_grup,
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

            st.session_state["son_kayit_mesaji"] = (
                f"**{ad_girdi.upper()}**, **{hedef_grup}** grubuna kaydedildi!"
            )
            st.rerun()

    if st.session_state.get("son_kayit_mesaji"):
        st.success(st.session_state.pop("son_kayit_mesaji"))

with col_liste:
    st.subheader("📚 Hafızadaki İlaçlar (Gruplara Göre)")
    if not db:
        st.info("Henüz kayıtlı ilaç yok.")
    else:
        kategoriler = gruplari_duzenle(db)
        for grup_adi, ilaclar in kategoriler.items():
            with st.expander(f"📁 {grup_adi} ({len(ilaclar)})", expanded=True):
                for ad, bilgi in ilaclar:
                    with st.container(border=True):
                        st.markdown(f"**{ad.upper()}** — *{bilgi.get('etken_madde', '-')}*")
                        st.caption(f"Kullanım: {bilgi.get('kullanim', '-')}")
                        if bilgi.get("yan_etkiler"):
                            st.caption("Yan etkiler: " + ", ".join(bilgi["yan_etkiler"]))
                        gorsel = gorsel_bul(ad)
                        if gorsel:
                            st.image(gorsel, width=140)

                        with st.popover("Grubu değiştir"):
                            secenekler = mevcut_gruplar + ["Yeni grup yaz..."]
                            varsayilan_idx = (
                                secenekler.index(grup_adi) if grup_adi in secenekler else 0
                            )
                            secilen = st.selectbox(
                                "Kategori",
                                options=secenekler,
                                index=varsayilan_idx,
                                key=f"grp_sel_{ad}",
                            )
                            yeni_grp = st.text_input(
                                "Yeni grup adı",
                                value="" if secilen != "Yeni grup yaz..." else "",
                                key=f"grp_txt_{ad}",
                            ).strip()
                            if st.button("Taşı", key=f"grp_btn_{ad}"):
                                hedef = (
                                    yeni_grp if secilen == "Yeni grup yaz..." else secilen
                                ) or "Diğer"
                                db[ad]["grup"] = grup_eslestir(hedef, db)
                                save_db(db)
                                st.rerun()

