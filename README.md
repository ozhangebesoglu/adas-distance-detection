# 🚗 Filo Aracı Kamerası için Nesne Tespiti ve Mesafe Tahmini

**Mersin Üniversitesi Erdemli UTBYO — Dijital Görüntü Çözümleme (2026)**

**Ekip:**
- Özhan Gebeşoğlu — 23430070056
- Seyit Can Göroğlu — 23430070044

📄 **Detaylı proje raporu:** [docs/RAPOR.md](docs/RAPOR.md) — yöntem, eğitim metrikleri, KITTI doğrulaması, grafikler ve sınırlamalar.

---

## 📌 Problem Tanımı

Filo araç takip sistemlerinde GPS verisi tek başına yeterli değildir; aracın **çevresinde ne olduğunu** ve **risklerin ne kadar yakın olduğunu** bilmek ADAS (Advanced Driver Assistance System) için kritiktir.

Bu proje, dashcam (sürüş kamerası) görüntüsünden:
1. **Yayaları, araçları, trafik ışıklarını** tespit eder (object detection)
2. Tespit edilen her nesnenin **kameraya uzaklığını** tahmin eder (monocular distance estimation)
3. 5 metreden yakın nesneler için **görsel uyarı** üretir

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

YOLO11m, **COCO-2017 trafik subset + Roboflow dashcam birleşik** veri (≈11.2k train /
1.7k val, 7 sınıf) üzerinde Google Colab T4 GPU'da fine-tune edildi (20 epoch, en iyi epoch 17).

| Görev | Metrik | Hedef | Gerçekleşen (birleşik veri) |
|---|---|---|---|
| Nesne tespiti | mAP@0.5 | > 0.60 | **0.584** |
| Nesne tespiti | mAP@0.5:0.95 | — | **0.379** |
| Nesne tespiti | Precision / Recall | > 0.70 / 0.65 | **0.760 / 0.502** |
| Mesafe tahmini | MAE (KITTI ground truth ile) | < 3 m (< 30 m mesafede) | **0.60 m** (< 30 m) |

> **Not (akademik dürüstlük):** mAP@0.5 = 0.584 hedefin (0.60) hemen altında. İki turlu
> eğitim: 1. tur sadece COCO (mAP 0.555) → 2. tur COCO+Roboflow birleşik (mAP **0.584**,
> precision 0.62→**0.76**). Önceki 89-görüntülük denemeye (mAP ≈ 0.087) göre **~6.7 kat**
> iyileşme. Precision yüksek (az yanlış tespit); recall artışı için daha çok/dengeli veri
> gerekir. Eğitim grafikleri: `docs/results.png`, `docs/confusion_matrix.png`, `docs/BoxPR_curve.png`.

### 🎯 Mesafe Doğrulama — KITTI Ground Truth

Mesafe tahmini, [KITTI](https://www.cvlibs.net/datasets/kitti/eval_object.php) veri setiyle
**gerçek mesafe (3D etiket) + gerçek kamera focal length (kalibrasyon, 707 px)** kullanılarak
uçtan uca doğrulandı (tespit + pinhole):

| Sınıf | Gerçek (GT) | Tahmin | Hata | Tespit IoU |
|---|---|---|---|---|
| person | 8.41 m | 7.81 m | **0.60 m** | 0.87 |
| car | 34.38 m | 31.83 m | **2.55 m** | 0.89 |
| car | 58.49 m | 54.12 m | 4.37 m | 0.67 |
| truck | 69.44 m | *tespit edilemedi (uzak/küçük)* | — | — |

- **< 30 m menzilde MAE ≈ 0.60 m** → hedef (< 3 m) tutturuldu; eşleşen tüm nesnelerde MAE ≈ 2.51 m.
- **Uzak nesnelerde (> 45 m)** hata büyüyor veya nesne kaçırılıyor — pinhole modelinin doğal
  sınırlaması (piksel başına mesafe duyarlılığı uzakta düşer).
- **Kritik:** Doğruluk, *kameraya özgü doğru focal length* ile elde edilir. KITTI'de bu kalibrasyondan
  gelir; sahada her cihaz için kalibre edilmelidir (chessboard veya bilinen-nesne kalibrasyonu).

## 📅 Yol Haritası

- **17 Mayıs (Pazar):** Repo kurulum + detector + distance + Streamlit ✅
- **18 Mayıs (Pazartesi):** maadaa.ai dashcam subset + COCO128 birleştirme ✅
- **19 Mayıs (Salı):** **Demo gösterimi** 🎯
- **20-25 Mayıs:** Custom training (YOLO11m, 7 sınıf), metrik raporu
- **26 Mayıs:** **Final sunum** 🎯

> **Veri evrimi notu:** Başlangıçta BDD100K, sonra maadaa.ai + COCO128 denendi; nihai
> sürümde **COCO-2017 7-sınıf subset (FiftyOne) + Roboflow Universe dashcam** kombinasyonuna
> geçildi ve YOLO11m bu veriyle Colab T4 GPU'da fine-tune edildi.

## 🔭 Gelecek Çalışma

1. **Recall ve sınıf dengesi** — daha çok/dengeli veri (özellikle bicycle, traffic light) ile duyarlılığı (0.50) artırma
2. **MiDaS karşılaştırması** — monoküler depth estimation modeliyle pinhole yöntemini karşılaştır
3. **Video desteği** — sadece görüntü değil, mp4 dosyası yükleme + nesne takibi
4. **Hız tahmini** — ardışık framelerde mesafe değişiminden göreli hız
5. **Edge dağıtım** — küçük model varyantı + INT8 quantization ile gerçek-zaman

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
