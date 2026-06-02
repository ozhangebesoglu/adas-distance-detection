"""
distance.py
===========
Monoküler (tek kamera) mesafe tahmini modülü.

NEDEN MONOKÜLER ÇÖZÜM?
----------------------
- Gözcü Mobil'in geliştirdiği kameralı takip cihazları tek lensli (filo araç maliyeti)
- Stereo (iki kamera) çözümü ürün maliyetini yükseltir ve montajı zorlaştırır
- LiDAR/radar pahalı, büyük ve filo cihazına entegre edilmesi maliyetli
- Tek kamera + akıllı algoritma = hem ucuz hem yeterli

YÖNTEM: PİNHOLE KAMERA MODELİ
-----------------------------
Temel fizik (benzer üçgenler ilkesi):

    piksel_yüksekliği     gerçek_yükseklik
    ───────────────────  =  ─────────────────
    focal_length              mesafe

Mesafeyi çekersek:

    mesafe = (gerçek_yükseklik × focal_length) / piksel_yüksekliği

Mantık:
    Aynı nesne kameradan uzaklaştıkça görüntüde daha küçük görünür.
    Eğer nesnenin gerçek dünyadaki yüksekliğini biliyorsak (yaya ~1.70 m,
    sedan otomobil ~1.50 m gibi), görüntüdeki piksel yüksekliğinden
    mesafeyi geri hesaplayabiliriz.

GERÇEK YÜKSEKLİK NEREDEN GELİYOR?
    Antropometrik ve otomotiv ortalamaları:
    - İnsan boyu ortalaması (yetişkin): ~1.70 m
    - Sedan otomobil yüksekliği: ~1.45-1.55 m
    - Şehir otobüsü: ~3.0-3.4 m
    - Kamyon (küçük-orta): ~2.8-3.2 m

YÖNTEMİN SINIRLAMALARI (sunumda dürüstçe söyleyeceğiz):
    1. Gerçek yükseklik ortalamadır → çocuk/yetişkin, sedan/SUV farkı hata yaratır
    2. Nesne tam dik durmuyorsa (eğimli yol, devrilmiş araç) hata büyür
    3. Çok uzak nesnelerde küçük piksel farkı = büyük mesafe farkı (hassasiyet düşer)
    4. Focal length kameraya özgü; her cihaz için kalibrasyon gerekir

GELİŞTİRME YOLU (final sunumda):
    - MiDaS / DPT monoküler depth estimation modelleri ile karşılaştırma
    - Ground truth olarak KITTI dataset'inden gerçek mesafelerle MAE/RMSE hesabı
"""

from typing import Optional, List, Dict, Any, Tuple


# ============================================================
# GERÇEK DÜNYA REFERANS YÜKSEKLİKLERİ (metre cinsinden)
# ============================================================
# NEDEN BU SINIFLAR? detector.py'daki TARGET_CLASSES ile birebir eşleşiyor.
# Yeni sınıf ekleyeceksen detector.py'da da güncellemen lazım.
REAL_HEIGHTS: Dict[str, float] = {
    "person": 1.70,         # yetişkin ortalaması
    "bicycle": 1.20,        # bisiklet + sürücüsüz, sadece çerçeve
    "car": 1.50,            # sedan ortalama
    "motorcycle": 1.10,
    "bus": 3.20,            # standart şehir otobüsü
    "truck": 3.00,          # küçük-orta kamyon ortalaması
    "traffic light": 0.80   # trafik ışığı kutusu yüksekliği
}


# ============================================================
# AŞAMA 1: ÇÖZÜNÜRLÜK-DUYARLI FOCAL LENGTH ÖLÇEKLEMESİ
# ============================================================
# NEDEN GEREKLİ?
#   Focal length piksel cinsindendir ve görüntü çözünürlüğüne bağlıdır.
#   Aynı kamera aynı sahneyi çekse bile:
#     - 1920×1080 → FL ≈ 800px
#     - 1280×720  → FL ≈ 533px
#     - 3840×2160 → FL ≈ 1600px
#   Ölçekleme yapılmazsa 720p görüntülerde mesafeler %30-40 şişer.
# ============================================================
BASE_WIDTH = 1920  # Referans çözünürlük (Full HD)


def scale_focal_length(image_width: int, user_fl: float = 800.0) -> float:
    """
    Focal length'i görüntü çözünürlüğüne göre orantılı ölçekle.

    Args:
        image_width: Yüklenen görüntünün piksel genişliği
        user_fl: Kullanıcının ayarladığı FL değeri (1920px referanslı)

    Returns:
        Çözünürlüğe göre ölçeklenmiş FL değeri

    Örnek:
        >>> scale_focal_length(1280, 800)   # 720p
        533.33
        >>> scale_focal_length(3840, 800)   # 4K
        1600.0
    """
    return user_fl * (image_width / BASE_WIDTH)


# ============================================================
# AŞAMA 3: ARAÇ TİPİNE GÖRE ADAPTİF REFERANS YÜKSEKLİK
# ============================================================
# NEDEN GEREKLİ?
#   Tüm arabaları 1.50m varsaymak hata kaynağı:
#     - Küçük hatchback (i20, Clio): ~1.30m → mesafe %15 şişer
#     - Sedan (Corolla): ~1.45m → mesafe %3 şişer
#     - SUV (Tucson): ~1.65m → mesafe %10 düşer
#   YOLOv8 "car" alt tiplerini ayırt edemez ama bbox en-boy oranı
#   (aspect ratio) görüş açısına ve araç tipine dair ipucu verir.
# ============================================================
def get_adaptive_height(class_name: str, bbox_width: int, bbox_height: int) -> float:
    """
    Bounding box aspect ratio'suna göre referans yüksekliği tahmin et.

    NEDEN ASPECT RATIO?
        - Geniş ve alçak bbox → araç yan görünüyor → sedan/hatchback
        - Dar ve uzun bbox → araç ön/arka görünüyor → muhtemelen SUV
        - Bu bir heuristiktir, kesin değildir; ama sabit 1.50m'den iyidir

    Args:
        class_name: Nesne sınıfı
        bbox_width: Bounding box piksel genişliği
        bbox_height: Bounding box piksel yüksekliği

    Returns:
        Tahmini gerçek dünya yüksekliği (metre)
    """
    if class_name != "car":
        return REAL_HEIGHTS.get(class_name, 1.50)

    aspect_ratio = bbox_width / max(bbox_height, 1)

    if aspect_ratio > 2.0:
        # Çok geniş → araç yandan görünüyor → sedan/hatchback
        return 1.45
    elif aspect_ratio < 1.0:
        # Dar ve uzun → ön/arka görünüm, muhtemelen SUV veya minivan
        return 1.65
    else:
        # Orta aralık → genel sedan ortalaması
        return 1.50


# ============================================================
# AŞAMA 4: BELİRSİZLİK HESABI
# ============================================================
# NEDEN GEREKLİ?
#   "6.0m" demek kesinlik ima eder. Ama pinhole modeli yaklaşık bir tahmin.
#   Düşük confidence → bbox daha az doğru → mesafe daha belirsiz.
#   "6.0m ± 1.2m" demek akademik dürüstlük ve gerçekçiliktir.
# ============================================================
def calculate_uncertainty(distance_m: float, confidence: float) -> float:
    """
    Mesafe tahmininin belirsizliğini (± metre) hesapla.

    FORMÜL:
        uncertainty = (1 - confidence) × distance × 0.3

    MANTIK:
        - confidence=0.95 → %1.5 belirsizlik → çok güvenilir
        - confidence=0.50 → %15 belirsizlik → dikkatli ol
        - Mesafe arttıkça mutlak belirsizlik de artar (fiziksel olarak doğru)

    Args:
        distance_m: Tahmini mesafe (metre)
        confidence: YOLO confidence skoru (0.0 - 1.0)

    Returns:
        Belirsizlik (± metre, 2 ondalık)
    """
    return round((1.0 - confidence) * distance_m * 0.3, 2)


def estimate_distance(
    bbox_height_px: int,
    class_name: str,
    focal_length_px: float = 800.0,
    bbox_width_px: int = 0
) -> Optional[float]:
    """
    Pinhole modeli ile mesafe tahmini.

    Args:
        bbox_height_px: Tespit edilen bounding box'ın piksel yüksekliği (y2 - y1)
        class_name: Nesne sınıfı (REAL_HEIGHTS sözlüğündeki anahtarlardan biri)
        focal_length_px: Kamera focal length değeri (piksel cinsinden)
            VARSAYILAN 800 ≈ tipik smartphone dashcam (1080p çözünürlük)
            ÜRETİMDE her kamera için kalibre edilmeli (chessboard ile)
        bbox_width_px: Bounding box piksel genişliği (opsiyonel).
            0'dan büyükse adaptif yükseklik tahmini kullanılır.

    Returns:
        Tahmini mesafe (metre, 2 ondalık). Eğer sınıf bilinmiyorsa veya
        bbox_height geçersizse None.

    Örnek:
        >>> # 200 piksel yüksekliğinde bir araba
        >>> estimate_distance(bbox_height_px=200, class_name="car", focal_length_px=800)
        6.0  # ≈ 6 metre uzakta

        >>> # 50 piksel yüksekliğinde bir yaya (daha uzak)
        >>> estimate_distance(bbox_height_px=50, class_name="person", focal_length_px=800)
        27.2  # ≈ 27 metre uzakta

    FORMÜLÜN TÜRETİMİ (sunumda anlatmak için):
        Pinhole kamera modelinde, sahnedeki bir nokta sensör düzlemine
        düz çizgiyle projekte edilir. Benzer üçgenler ilkesinden:
            (piksel_yüksekliği) / (focal_length) = (gerçek_yükseklik) / (mesafe)
        Mesafeyi yalnız bırakırsak:
            mesafe = (gerçek_yükseklik × focal_length) / piksel_yüksekliği
    """
    # Sınıf bilinmiyorsa referans yüksekliğimiz yok → mesafe hesaplayamayız
    if class_name not in REAL_HEIGHTS:
        return None

    # Sıfıra bölme koruması (teorik olarak olmamalı ama bbox dejenere olabilir)
    if bbox_height_px <= 0:
        return None

    # Aşama 3: Adaptif yükseklik — bbox aspect ratio'suna göre ayarla
    if bbox_width_px > 0:
        real_height_m = get_adaptive_height(class_name, bbox_width_px, bbox_height_px)
    else:
        real_height_m = REAL_HEIGHTS[class_name]

    distance_m = (real_height_m * focal_length_px) / bbox_height_px

    # 2 ondalık → "5.23 m" gibi makul okunabilirlik
    return round(distance_m, 2)


def add_distances_to_detections(
    detections: List[Dict[str, Any]],
    focal_length_px: float = 800.0,
    image_width: int = 1920
) -> List[Dict[str, Any]]:
    """
    Detection listesindeki her elemana 'distance_m' ve 'uncertainty_m' alanı ekle.

    Detector ve Streamlit arasındaki köprü fonksiyon.
    NEDEN AYRI FONKSİYON?
        - Single Responsibility: detector tespit eder, distance hesaplar
        - Test edilebilirlik: mock detection list ile bağımsız test edilir
        - Esneklik: ileride MiDaS ile değiştirmek istersek sadece bu fonksiyon değişir

    Args:
        detections: ObjectDetector.detect() çıktısı
        focal_length_px: Kullanıcının ayarladığı FL değeri (1920px referanslı)
        image_width: Yüklenen görüntünün piksel genişliği (çözünürlük ölçeklemesi için)

    Returns:
        Aynı liste, her elemana 'distance_m' ve 'uncertainty_m' eklenmiş halde.
    """
    # Aşama 1: Çözünürlüğe göre FL ölçekle
    scaled_fl = scale_focal_length(image_width, focal_length_px)

    for det in detections:
        det["distance_m"] = estimate_distance(
            bbox_height_px=det["bbox_height_px"],
            class_name=det["class_name"],
            focal_length_px=scaled_fl,
            bbox_width_px=det.get("bbox_width_px", 0)
        )

        # Aşama 4: Belirsizlik hesabı
        if det["distance_m"] is not None:
            det["uncertainty_m"] = calculate_uncertainty(
                det["distance_m"], det.get("confidence", 0.5)
            )
        else:
            det["uncertainty_m"] = None

    return detections

def calibrate_focal_length(
    bbox_height_px: int,
    real_height_m: float,
    known_distance_m: float
) -> float:
    """
    Bilinen mesafedeki bir nesneden focal length'i geri hesapla.
 
    NEDEN BU FONKSİYON GEREKLİ?
        Pinhole formülünde 3 değişken var: gerçek_yükseklik, focal_length, piksel_yüksekliği.
        Eğer 3'ünü de biliyorsak distance'ı çözeriz. Eğer focal_length bilinmiyorsa
        (her kamera farklı), bilinen bir mesafeyle onu geri hesaplarız.
        Bu işleme "kamera kalibrasyonu" denir.
 
    NASIL KULLANILIR (demo öncesi):
        1. Test resmindeki referans bir araç seç (ör. sağdaki turuncu ~3m uzakta)
        2. Streamlit'i çalıştır, debug ile o aracın bbox_height_px değerini al
        3. Bu fonksiyona ver, doğru focal length çıksın
        4. Streamlit_app.py'da slider default değerini bununla değiştir
 
    Formül (pinhole denkleminden tersine çözüm):
        focal_length = (bbox_height_px × known_distance_m) / real_height_m
 
    Args:
        bbox_height_px: Bilinen nesnenin bbox piksel yüksekliği
        real_height_m: Nesnenin gerçek yüksekliği (metre)
        # known_distance_m: Şerit metreyle ölçülmüş gerçek mesafe (metre)
 
    Returns:
        O kamera için focal length değeri (piksel)
    """
    if bbox_height_px <= 0 or real_height_m <= 0:
        raise ValueError("bbox_height_px ve real_height_m pozitif olmalı")
 
    return (bbox_height_px * known_distance_m) / real_height_m
 

if __name__ == "__main__":
    """
    Hızlı test (gerçek YOLO çıktısı olmadan):
        python -m src.distance
    """
    # Sahte detection listesi (YOLO çıktısını taklit ediyor)
    fake_detections = [
        {"class_name": "person", "bbox_height_px": 200, "bbox_width_px": 80, "confidence": 0.9},
        {"class_name": "car", "bbox_height_px": 300, "bbox_width_px": 500, "confidence": 0.85},
        {"class_name": "car", "bbox_height_px": 80, "bbox_width_px": 60, "confidence": 0.7},   # uzak, SUV
        {"class_name": "truck", "bbox_height_px": 500, "bbox_width_px": 400, "confidence": 0.95},
    ]

    results = add_distances_to_detections(fake_detections, focal_length_px=800, image_width=1920)
    print(f"{'Sınıf':15s} {'Yükseklik':12s} {'Mesafe':10s} {'Belirsizlik':12s}")
    print("-" * 55)
    for det in results:
        unc = f"± {det['uncertainty_m']}m" if det.get('uncertainty_m') else "-"
        print(f"{det['class_name']:15s} {det['bbox_height_px']}px"
              f"{'':6s} {det['distance_m']} m {'':3s} {unc}")
