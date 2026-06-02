# 🚗 Filo Aracı Kamerası için Nesne Tespiti ve Mesafe Tahmini

**Mersin Üniversitesi Erdemli UTBYO — Dijital Görüntü Çözümleme (2026)**

**Ekip:**
- Özhan Gebeşoğlu — 23430070056
- Seyit Can Göroğlu

> Aynı ders kapsamında farklı bir ekibin **Türkçe Fatura/Makbuz OCR** projesi
> `../fatura-ocr/` dizininde mevcuttur (Eren Kamil Göksel · Burak Sağlam · Mehmet Safi Ceylan).
> İki proje birlikte: deep learning (YOLO) + klasik DGÇ (Canny, Hough, Sauvola, regex).

---

## 📌 Problem Tanımı

Filo araç takip sistemlerinde GPS verisi tek başına yeterli değildir; aracın **çevresinde ne olduğunu** ve **risklerin ne kadar yakın olduğunu** bilmek ADAS (Advanced Driver Assistance System) için kritiktir.

Bu proje, dashcam (sürüş kamerası) görüntüsünden:
1. **Yayaları, araçları, trafik ışıklarını** tespit eder (object detection)
2. Tespit edilen her nesnenin **kameraya uzaklığını** tahmin eder (monocular distance estimation)
3. 5 metreden yakın nesneler için **görsel uyarı** üretir

## 🎯 Motivasyon

Şu anda **Gözcü Mobil Bilgi ve İletişim Teknolojileri** firmasında part-time yazılım tasarımcısı olarak GPS/IoT tabanlı filo takip sistemleri geliştirmekteyim. Firma yeni nesil ürün olarak **kameralı takip cihazı** üzerinde çalışmakta; bu proje o ürünün **yazılım modülü prototipidir**.

Akademik gereksinim + endüstri ihtiyacı bir arada karşılanmaktadır.

## 🛠️ Teknik Yığın

| Katman | Teknoloji | Neden? |
|---|---|---|
| Nesne tespiti | YOLO11m (Ultralytics) | Güncel nesil, yolov8n'den belirgin daha doğru; COCO pretrained, transfer learning kolay |
| Mesafe tahmini | Pinhole camera model | Fizik tabanlı, açıklanabilir, kalibrasyon dışında ek model gerektirmez |
| Web arayüzü | Streamlit | Pure Python, hızlı prototipleme, demo için yeterli |
| Veri seti | COCO-2017 trafik subset + Roboflow dashcam | 7 hedef sınıf; COCO hacim, Roboflow dashcam alan-uyumu sağlar |
| Eğitim ortamı | Google Colab (T4 GPU) | Yerelde GPU yok; colab-mcp ile uzaktan eğitim |
| Görüntü işleme | OpenCV | Endüstri standardı, OpenCV-Python köprüsü |

## 📂 Klasör Yapısı (gerçek)

```
adas-distance-detection/
├── src/
│   ├── __init__.py
│   ├── detector.py        # YOLO wrapper; sınıf eşlemesi model.names'ten dinamik (best.pt ↔ pretrained)
│   └── distance.py        # Pinhole + adaptif yükseklik + belirsizlik (4 aşama)
├── app/
│   └── streamlit_app.py   # Web arayüzü (sidebar + interaktif kalibrasyon)
├── .streamlit/
│   └── config.toml        # Açık/temiz tema (beyaz zemin + mavi accent, gradient yok)
├── scripts/
│   ├── prepare_dataset.py     # (eski) maadaa.ai dashcam → YOLO format
│   ├── merge_coco_dashcam.py  # (eski) COCO128 trafik subset birleştirici
│   └── train.py               # YOLO11m fine-tuning (25 epoch, lr0=0.001, AdamW)
├── models/
│   └── best.pt            # Fine-tune edilmiş model (Colab'dan indirilir; varsa app bunu kullanır)
├── data/
│   ├── data.yaml          # 7 sınıf tanımı (asıl eğitim verisi Colab'da üretilir)
│   ├── images/{train,val}
│   └── labels/{train,val}
├── docs/
│   ├── IMPLEMENTATION_PLAN.md   # 6 fazlı yükseltme planı
│   └── pipeline_verification.md # API doğrulama raporu
├── yolov8n.pt             # Yedek pretrained ağırlık (best.pt yoksa)
├── Test.jpg
├── requirements.txt
└── README.md
```

> **Veri/eğitim notu:** 7 sınıflı birleşik dataset (COCO trafik subset + Roboflow dashcam)
> Google Colab T4 GPU üzerinde üretilir ve eğitilir; `best.pt` Drive'dan `models/`'a indirilir.
> Eski `prepare_dataset.py` / `merge_coco_dashcam.py` 5-sınıflı ilk sürümden kalmadır.

## 🚀 Kurulum & Çalıştırma

```bash
# 1. Bağımlılıkları yükle
python -m venv venv
source venv/bin/activate          # Linux/Mac
pip install -r requirements.txt

# 2. Detector sanity check (test.jpg gerekli)
python -m src.detector

# 3. Mesafe modülü sanity check
python -m src.distance

# 4. Streamlit dashboard'u başlat
streamlit run app/streamlit_app.py
```

## 🧮 Mesafe Tahmini — Yöntem

Pinhole kamera modelinin benzer üçgenler ilkesi:

```
piksel_yüksekliği   gerçek_yükseklik
─────────────────  =  ──────────────
   focal_length         mesafe
```

Çözünce:

```
mesafe = (gerçek_yükseklik × focal_length) / piksel_yüksekliği
```

**Referans yükseklikler** (gerçek dünya ortalamaları):
- İnsan: 1.70 m
- Bisiklet: 1.20 m
- Otomobil: 1.50 m
- Motosiklet: 1.10 m
- Otobüs: 3.20 m
- Kamyon: 3.00 m
- Trafik ışığı: 0.80 m

**Sınırlamalar (sunumda dürüstçe söylenecek):**
- Referans yükseklik bir ortalamadır (yetişkin/çocuk farkı hata yaratır)
- Eğimli yolda nesne tam dik durmuyorsa hata büyür
- Çok uzak nesnelerde piksel farkı küçük → hassasiyet düşer
- Focal length kameraya özgü; her cihaz için kalibre edilmeli

## 🚗 Ego Araç Filtresi (alttan ROI kırpma)

Dashcam genelde **kendi aracımızın kaputunu** (alt-orta bölge) görür; model bunu büyük
ve çok yakın bir "car" sanıp **sahte 5 m yakınlık uyarısı** üretir. Çözüm: arayüzde
**"Alttan yoksay (%)"** slider'ı (ROI). Görüntünün alt %N bandına *tamamen* düşen
(bbox üst kenarı sınır çizgisinin altında) tespitler ego araç kabul edilip elenir;
yola taşan gerçek nesneler korunur.

- Varsayılan **0 = kapalı** (sürpriz filtreleme yok)
- Kaput uyarı veriyorsa **~15-25** arası ayarlanır (görünme oranı cihaza özgü)
- Elenen tespit sayısı bilgi olarak gösterilir; görselde gri sınır çizgisi çizilir

## 📊 Değerlendirme Metrikleri

YOLO11m, COCO-2017 7-sınıf subset (2500 train / 500 val) üzerinde Google Colab
T4 GPU'da fine-tune edildi (50 epoch, en iyi sonuç epoch 26).

| Görev | Metrik | Hedef | Gerçekleşen (1. tur, sadece COCO) |
|---|---|---|---|
| Nesne tespiti | mAP@0.5 | > 0.60 | **0.555** |
| Nesne tespiti | mAP@0.5:0.95 | — | **0.344** |
| Nesne tespiti | Precision / Recall | > 0.70 / 0.65 | **0.617 / 0.542** |
| Mesafe tahmini | MAE (KITTI ground truth ile) | < 3 m (< 30 m mesafede) | (değerlendirilecek) |

> **Not (akademik dürüstlük):** mAP@0.5 = 0.555 hedefin (0.60) biraz altında ama
> önceki 89-görüntülük denemeye (mAP ≈ 0.087) göre **~6.4 kat** iyileşme. Roboflow
> dashcam verisiyle birleşik (~13k görüntü) 2. tur eğitimi araç sınıflarını daha da
> güçlendirmek üzere planlandı (GPU kotası nedeniyle bu sürümde 1. tur modeli kullanıldı).
> Eğitim grafikleri: `docs/results.png`, `docs/confusion_matrix.png`.

## 📅 Yol Haritası

- **17 Mayıs (Pazar):** Repo kurulum + detector + distance + Streamlit ✅
- **18 Mayıs (Pazartesi):** maadaa.ai dashcam subset + COCO128 birleştirme ✅
- **19 Mayıs (Salı):** **Demo gösterimi** 🎯 + **2. proje (fatura-ocr) iskeleti** ✅
- **20-25 Mayıs:** Custom training (89 → 1500+ veri), MiDaS karşılaştırması, metrik raporu
- **26 Mayıs:** **Final sunum** 🎯 (her iki proje birlikte)

> **Veri evrimi notu:** Başlangıçta BDD100K, sonra maadaa.ai + COCO128 denendi; nihai
> sürümde **COCO-2017 7-sınıf subset (FiftyOne) + Roboflow Universe dashcam** kombinasyonuna
> geçildi ve YOLO11m bu veriyle Colab T4 GPU'da fine-tune edildi.

## 🔭 Gelecek Çalışma

1. **Birleşik veri 2. turu** — COCO + Roboflow (~13k görüntü) ile yeniden eğitim (GPU kotası bekleniyor)
2. **MiDaS karşılaştırması** — monoküler depth estimation modeliyle pinhole yöntemini karşılaştır
3. **Video desteği** — sadece görüntü değil, mp4 dosyası yükleme
4. **Hız tahmini** — ardışık framelerde mesafe değişiminden göreli hız

## 📚 Referanslar

- Redmon et al., *YOLO: Real-Time Object Detection*
- Berkeley DeepDrive — BDD100K: https://bdd-data.berkeley.edu/
- Hartley & Zisserman, *Multiple View Geometry in Computer Vision* (Pinhole modeli)
- Ranftl et al., *Towards Robust Monocular Depth Estimation* (MiDaS)

## 📄 Lisans

Bu proje **GNU General Public License v3.0 (GPL-3.0)** ile lisanslanmıştır — bkz. [LICENSE](LICENSE).

- Kodu görebilir, kullanabilir, değiştirebilir ve dağıtabilirsiniz.
- Ancak **türev çalışmalar da GPL-3.0 (açık kaynak) olmak zorundadır** — bu proje
  kapalı-kaynak/tescilli bir ticari ürüne gömülemez (copyleft).
- Yazılım "olduğu gibi", garanti olmaksızın sağlanır.

© 2026 Özhan Gebeşoğlu · Seyit Can Göroğlu — Mersin Üniversitesi Erdemli UTBYO
