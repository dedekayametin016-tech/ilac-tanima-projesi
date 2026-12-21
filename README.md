\# İlaç Tanıma ve CV Doğrulama Projesi



Streamlit tabanlı ilaç kutusu tanıma uygulaması. Fotoğraftan Gemini ile yapılandırılmış ilaç bilgisi çıkarır; buna ek olarak yerel OCR çapraz doğrulama, form sınıflandırma, görsel benzerlik araması, perspektif/eğiklik düzeltme, GrabCut maskeleme ve ambalaj anomali ısı haritası üretir.



\## Özellikler



\- \*\*Gemini Destekli Bilgi Çıkarma:\*\* İlaç adı, grup, etken madde, takma adlar, kullanım alanı ve yan etkileri otomatik doldurma.

\- \*\*Yerel OCR \& Çapraz Doğrulama (`cv/ocr\_verify.py`):\*\* EasyOCR (veya Tesseract fallback) ile metin okuma, Laplacian keskinlik skoru, virgüllü yüzde/dozaj regex eşleştirme ve güven puanı.

\- \*\*Geometri \& Maskeleme (`cv/geometry\_mask.py`):\*\* Perspektif düzeltme / eğiklik giderme (deskew) ve GrabCut arka plan maskeleme ile kutu kırpma.

\- \*\*Ambalaj Anomali Analizi (`cv/anomaly.py`):\*\* Maskelenmiş kutu yüzeyinde parlama, gölge, kenar/güvenlik bandı riski ve beyaz/pastel kutu kalibrasyonlu anomali skoru + ısı haritası.

\- \*\*Görsel Benzerlik \& Form Tahmini (`cv/vision\_models.py`):\*\* `images/` klasöründeki kayıtlı kutularla benzerlik adayları, form tahmini (`krem / tüp`, `şişe / dikey kutu` vb.) ve isteğe bağlı YOLO ağırlığı (`cv/models/yolo\_ilac.pt`) desteği.

\- \*\*Yerel Hafıza (`data/ilac\_bilgi.json`):\*\* Gruplara göre listeleme, grup taşıma ve görsel eşleştirme.



\## Proje Yapısı



```text

ilac\_tanima\_projesi/

├── app.py

├── cv/

│   ├── anomaly.py

│   ├── geometry\_mask.py

│   ├── ocr\_verify.py

│   └── vision\_models.py

├── data/

│   └── ilac\_bilgi.json

├── images/

└── README.md

```



\## Kurulum ve Çalıştırma



1\. Sanal ortamı oluşturun ve aktif edin (Windows):

&#x20;  ```cmd

&#x20;  python -m venv .venv

&#x20;  .venv\\Scripts\\activate

&#x20;  ```

2\. Gerekli paketleri kurun (`streamlit`, `google-genai`, `opencv-python`, `numpy`, `rapidfuzz`, `easyocr`, `pillow`).

3\. API anahtarını tanımlayın:

&#x20;  ```cmd

&#x20;  setx GEMINI\_API\_KEY "API\_ANAHTARINIZ"

&#x20;  ```

&#x20;  \*(İsterseniz uygulama içindeki sol menüden de girebilirsiniz.)\*

4\. Uygulamayı başlatın:

&#x20;  ```cmd

&#x20;  streamlit run app.py

&#x20;  ```



\## Notlar



\- Düşük kontrastlı veya yansımalı kutularda EasyOCR `%` işaretini bozuk okuyabilir; bu durumda Gemini çıkarımı ve ısı haritası birlikte değerlendirilmelidir.

\- Eğitimli özel YOLO modeli yoksa uygulama otomatik olarak ROI fallback modunda çalışır.

\- API anahtarını repoya veya ekran görüntülerine sızdırmayın; gerekirse düzenli olarak yenileyin.



