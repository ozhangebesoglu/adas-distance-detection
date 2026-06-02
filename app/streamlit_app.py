"""
streamlit_app.py
================
Web arayüzü — kullanıcı görüntü yükler, sistem bbox + sınıf + mesafe gösterir.

NEDEN STREAMLIT?
----------------
- Hocanın gereksinimi: "Streamlit veya Flask"
- Streamlit Python'da pure-Python UI yazmaya izin verir → HTML/JS bilmek gerekmez
- Demo için ideal: ~150 satırda profesyonel görünümlü arayüz çıkar
- Production değil, akademik demo için sweet spot
- Caching, slider, file upload gibi widget'lar built-in

NEDEN FLASK DEĞİL?
------------------
- Flask backend + HTML/JS frontend ayrı geliştirilir → 3 kat süre
- Bizim ihtiyacımız upload + görüntü göster + basit tablo; Streamlit yeter
- Demo'da hocaya "neden Streamlit?" derse: "Hızlı prototip için fit"

AKIŞ:
    1. Kullanıcı sidebar'dan focal length / confidence ayarlar
    2. Bir dashcam görüntüsü yükler (jpg/png)
    3. ObjectDetector ile inference (cache'li)
    4. add_distances_to_detections ile mesafe hesabı (çözünürlük ölçeklemeli)
    5. OpenCV ile bbox + etiket çiz (belirsizlik dahil)
    6. st.image ile göster + sağda tablo halinde özet

KALİBRASYON SİSTEMİ (YENİ):
    - Aşama 1: Çözünürlük-duyarlı FL ölçeklemesi (otomatik)
    - Aşama 2: İnteraktif sahne-içi kalibrasyon aracı
    - Aşama 3: Adaptif referans yükseklik (aspect ratio tabanlı, otomatik)
    - Aşama 4: Belirsizlik gösterimi (± metre)
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st
import cv2
import numpy as np
import pandas as pd
from PIL import Image

from src.detector import ObjectDetector
from src.distance import (
    add_distances_to_detections,
    calibrate_focal_length,
    scale_focal_length,
    REAL_HEIGHTS
)


# =====================================================================
# Sayfa konfigürasyonu — st.set_page_config() en üstte tek seferde çağrılır
# =====================================================================
st.set_page_config(
    page_title="ADAS - Nesne Tespiti ve Mesafe Tahmini",
    page_icon="🚗",
    layout="wide"  # geniş layout → görüntü + tablo yan yana sığar
)


st.title("🚗 Filo Aracı Kamerası — Nesne Tespiti ve Mesafe Tahmini")
st.markdown(
    "**Dijital Görüntü Çözümleme — Dönem Projesi**  \n"
    "Dashcam görüntüsünden yaya, araç, trafik ışığı gibi nesneleri tespit eder "
    "ve her birinin kameraya uzaklığını tahmin eder."
)


# =====================================================================
# Model yükleme (cache'li)
# =====================================================================
# NEDEN @st.cache_resource?
#     Streamlit her kullanıcı etkileşiminde script'i baştan çalıştırır.
#     Cache olmasa YOLO modeli her seferinde sıfırdan yüklenir → ~5 sn gecikme.
#     cache_resource = ağır nesneleri (model, db connection) saklamak için.
# =====================================================================
@st.cache_resource
def load_detector():
    """Detector'ı tek sefer yükle, sonraki çağrılarda cache'den oku.

    Fine-tune edilmiş model (models/best.pt) varsa onu, yoksa COCO pretrained
    yolov8n.pt'yi yükler. Hangisinin kullanıldığını çağıran tarafa bildirir.
    """
    best = Path(__file__).resolve().parent.parent / "models" / "best.pt"
    if best.exists():
        return ObjectDetector(model_path=str(best), conf_threshold=0.4), "YOLO11m (fine-tuned)"
    return ObjectDetector(model_path="yolov8n.pt", conf_threshold=0.4), "YOLOv8n (COCO pretrained)"


detector, _model_label = load_detector()


# =====================================================================
# Sidebar — kullanıcı ayarları
# =====================================================================
with st.sidebar:
    st.header("⚙️ Ayarlar")

    focal_length = st.slider(
        "Focal Length (piksel)",
        min_value=400, max_value=1500, value=800, step=50,
        help="Kameraya göre değişir. Smartphone dashcam ~800 piksel. "
             "Üretim filo kamerası için chessboard ile kalibre edilmeli. "
             "Bu değer 1920px (Full HD) referanslıdır; farklı çözünürlüklerde "
             "otomatik ölçekleme yapılır."
    )

    conf_threshold = st.slider(
        "Confidence Eşiği",
        min_value=0.10, max_value=0.90, value=0.40, step=0.05,
        help="Düşük → daha çok tespit ama false positive artar. "
             "Yüksek → daha az ama temiz tespit."
    )
    # Slider değiştiğinde detector'ın eşiğini güncelle
    detector.conf_threshold = conf_threshold

    # =================================================================
    # EGO ARAÇ FİLTRESİ — alttan ROI kırpma
    # =================================================================
    # NEDEN GEREKLİ?
    #   Dashcam genelde kendi aracımızın kaputunu (alt-orta bölge) görür.
    #   Model bunu büyük + çok yakın bir "car" sanıp sahte 5m uyarısı verir.
    #   Görüntünün alt %N'ine tamamen düşen tespitler ego araç kabul edilip
    #   atılır. N kameraya göre ayarlanır (kaput görünme oranı cihaza özgü).
    # =================================================================
    ignore_bottom_pct = st.slider(
        "Alttan yoksay (%) — ego araç kaputu",
        min_value=0, max_value=40, value=0, step=5,
        help="Görüntünün alt %N bandına TAMAMEN düşen tespitleri (kendi araç "
             "kaputu gibi) yok sayar. 0 = kapalı. Kaput sahte 5m uyarısı "
             "veriyorsa artırın (tipik dashcam için ~15-25)."
    )

    st.markdown("---")

    # =================================================================
    # AŞAMA 2: İNTERAKTİF KALİBRASYON ARACI
    # =================================================================
    # NEDEN BU ARAÇ?
    #   Her kameranın focal length'i farklıdır. FL=800 varsayımdır.
    #   Kullanıcı bildiği bir nesnenin mesafesini girerek kameraya özgü
    #   doğru FL değerini otomatik hesaplatabilir.
    #   Bir kez kalibre → aynı kamerayla çekilen tüm görüntülerde doğru mesafe.
    # =================================================================
    st.header("🎯 Kalibrasyon Aracı")
    cal_enabled = st.checkbox(
        "Kalibrasyon Modunu Aç",
        value=False,
        help="Bir tespiti seçerek bilinen mesafeyi girin. "
             "Sistem focal length'i otomatik hesaplar."
    )

    if cal_enabled:
        st.info(
            "📌 **Nasıl kullanılır?**\n"
            "1. Bir görüntü yükle\n"
            "2. Aşağıda tespit listesi çıkacak\n"
            "3. Referans nesneyi seç\n"
            "4. Gerçek mesafeyi gir\n"
            "5. FL otomatik hesaplanır"
        )
        cal_real_distance = st.number_input(
            "Bilinen gerçek mesafe (metre)",
            min_value=1.0, max_value=100.0, value=5.0, step=0.5,
            help="Seçtiğiniz nesnenin gerçek uzaklığı (şeritle ölçülmüş veya tahmin)"
        )

    st.markdown("---")
    st.markdown("### 📊 Proje Bilgisi")
    st.markdown("**Veri seti:** COCO + Roboflow (7 sınıf, dashcam)")
    st.markdown(f"**Model:** {_model_label}")
    st.markdown("**Mesafe yöntemi:** Pinhole / referans yükseklik")
    st.markdown("**Kalibrasyon:** Çözünürlük ölçekleme + interaktif")


# =====================================================================
# Yardımcı fonksiyon — görüntü üzerine overlay çiz
# =====================================================================
def _labels_overlap(rect_a, rect_b):
    """
    İki etiket dikdörtgeninin çakışıp çakışmadığını kontrol et.

    Her dikdörtgen (x1, y1, x2, y2) formatında.
    NEDEN BU FONKSİYON?
        Yan yana duran nesnelerde etiketler üst üste biniyor ve
        okunamaz hale geliyor. Çakışma kontrolü ile etiketleri
        otomatik olarak yukarı kaydırıyoruz.
    """
    ax1, ay1, ax2, ay2 = rect_a
    bx1, by1, bx2, by2 = rect_b
    return ax1 < bx2 and ax2 > bx1 and ay1 < by2 and ay2 > by1


def draw_detections(image: np.ndarray, detections: list) -> np.ndarray:
    """
    Görüntü üzerine bbox + sınıf + güven + mesafe yazısı çiz.
    Çakışan etiketleri otomatik yukarı kaydırarak okunabilirliği sağlar.

    Renk kodu (BGR formatında, OpenCV standart):
        - Yaya (kırmızı):     en kritik tehlike
        - Araç (yeşil):       normal trafik akışı
        - Trafik ışığı (sarı): uyarı
        - Bisiklet (turuncu): savunmasız kullanıcı

    ÇAKIŞMA ÖNLEME ALGORİTMASI:
        1. Her etiketin (x, y, w, h) dikdörtgenini hesapla
        2. Önceki etiketlerle çakışma kontrolü yap
        3. Çakışıyorsa etiketi yukarı kaydır (en fazla 5 adım)
        4. Bu sayede yan yana nesnelerin etiketleri basamaklı görünür
    """
    # BGR renkler. Açık/beyaz zeminde kontrast için saf parlak tonlar yerine
    # biraz koyulaştırılmış değerler (görüntü RGB'ye çevrilip gösterildiğinden
    # bunlar görselde doğru renge dönüşür).
    color_map = {
        "person":        (0, 0, 220),     # kırmızı (en kritik)
        "car":           (0, 140, 0),     # koyu yeşil
        "truck":         (0, 110, 0),     # daha koyu yeşil
        "bus":           (0, 90, 0),
        "motorcycle":    (0, 160, 90),
        "bicycle":       (210, 90, 0),    # turuncu
        "traffic light": (0, 170, 170)    # koyu sarı/hardal
    }

    # Daha önce yerleştirilmiş etiketlerin dikdörtgenlerini tut
    placed_labels = []
    FONT = cv2.FONT_HERSHEY_SIMPLEX
    FONT_SCALE = 0.45
    FONT_THICKNESS = 1
    LABEL_PAD = 4  # etiket iç boşluğu (piksel)

    for det in detections:
        x1, y1, x2, y2 = det["bbox"]
        color = color_map.get(det["class_name"], (255, 0, 0))

        # 5m'den yakın nesneler için kalın çerçeve (ADAS vurgusu)
        thickness = 3 if (det["distance_m"] is not None and det["distance_m"] < 5.0) else 2

        # Bounding box dikdörtgeni
        cv2.rectangle(image, (x1, y1), (x2, y2), color, thickness)

        # Kısa etiket metni: "car .81 | 7.9m" (belirsizlik tabloda gösterilir)
        distance_str = f"{det['distance_m']}m" if det["distance_m"] is not None else "?"
        label = f"{det['class_name']} .{int(det['confidence']*100):02d} {distance_str}"

        # Etiket boyutunu ölç
        (tw, th), _ = cv2.getTextSize(label, FONT, FONT_SCALE, FONT_THICKNESS)

        # Etiket konumu — bbox'ın üstünde başla
        label_x = x1
        label_y = y1  # dikdörtgenin alt kenarı (metin yukarı doğru yazılır)

        # Etiket dikdörtgeni (arka plan)
        label_rect = (
            label_x,
            label_y - th - LABEL_PAD * 2,
            label_x + tw + LABEL_PAD * 2,
            label_y
        )

        # Çakışma kontrolü — çakışıyorsa yukarı kaydır (en fazla 8 adım)
        shift_step = th + LABEL_PAD * 2 + 2  # bir etiket yüksekliği + boşluk
        for _ in range(8):
            overlap = False
            for placed in placed_labels:
                if _labels_overlap(label_rect, placed):
                    overlap = True
                    break
            if not overlap:
                break
            # Yukarı kaydır
            label_y -= shift_step
            label_rect = (
                label_x,
                label_y - th - LABEL_PAD * 2,
                label_x + tw + LABEL_PAD * 2,
                label_y
            )

        # Ekran dışına taşmayı engelle
        if label_rect[1] < 0:
            label_y = th + LABEL_PAD * 2
            label_rect = (
                label_x,
                0,
                label_x + tw + LABEL_PAD * 2,
                label_y
            )

        # Etiket arka planı çiz
        cv2.rectangle(
            image,
            (label_rect[0], label_rect[1]),
            (label_rect[2], label_rect[3]),
            color, -1
        )

        # Etiket yazısı (beyaz)
        cv2.putText(
            image, label,
            (label_x + LABEL_PAD, label_y - LABEL_PAD),
            FONT, FONT_SCALE, (255, 255, 255), FONT_THICKNESS, cv2.LINE_AA
        )

        # Bu etiketin konumunu kaydet
        placed_labels.append(label_rect)

    return image


# =====================================================================
# Ana arayüz — dosya yükleme + inference + sonuç
# =====================================================================
uploaded_file = st.file_uploader(
    "Bir dashcam görüntüsü yükle (jpg, png)",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    # ----- Görüntüyü oku ve OpenCV formatına çevir -----
    # PIL: RGB formatında okur (web standart)
    # OpenCV/YOLO: BGR formatı bekler
    pil_image = Image.open(uploaded_file).convert("RGB")
    image_rgb = np.array(pil_image)
    image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)

    # Görüntü boyutları (Aşama 1: çözünürlük ölçeklemesi için)
    img_height, img_width = image_bgr.shape[:2]

    # ----- Inference + mesafe -----
    with st.spinner("Tespit yapılıyor..."):
        detections = detector.detect(image_bgr)

        # Ego araç filtresi: alt %N bandına TAMAMEN düşen tespitleri at.
        # "Tamamen" = bbox üst kenarı (y1) ego çizgisinin altında. Böylece
        # yola taşan ama yukarıdan başlayan gerçek nesneler korunur, sadece
        # dipteki kaput gibi tümüyle alt bantta olanlar elenir.
        ego_removed = 0
        if ignore_bottom_pct > 0:
            ego_line_y = img_height * (1 - ignore_bottom_pct / 100.0)
            kept = [d for d in detections if d["bbox"][1] < ego_line_y]
            ego_removed = len(detections) - len(kept)
            detections = kept

        # Aşama 1 + 3 + 4: Çözünürlük ölçekleme + adaptif yükseklik + belirsizlik
        detections = add_distances_to_detections(
            detections,
            focal_length_px=focal_length,
            image_width=img_width
        )

    # Ego filtre bilgisi (şeffaflık)
    if ignore_bottom_pct > 0:
        st.caption(
            f"🚗 Ego araç filtresi: alttan %{ignore_bottom_pct} yoksayıldı — "
            f"{ego_removed} tespit elendi."
        )

    # Çözünürlük bilgisi (kullanıcıya şeffaflık)
    scaled_fl = scale_focal_length(img_width, focal_length)
    if img_width != 1920:
        st.caption(
            f"📐 Görüntü çözünürlüğü: {img_width}×{img_height} — "
            f"FL otomatik ölçeklendi: {focal_length} → {scaled_fl:.0f} px"
        )

    # ----- Görüntü üzerine overlay -----
    # image_bgr.copy() → orijinali bozma (Streamlit yeniden çağırınca tekrar çalışır)
    annotated_bgr = draw_detections(image_bgr.copy(), detections)

    # Ego filtre sınırını göster (alttaki yoksayılan bant)
    if ignore_bottom_pct > 0:
        line_y = int(img_height * (1 - ignore_bottom_pct / 100.0))
        cv2.line(annotated_bgr, (0, line_y), (img_width, line_y), (128, 128, 128), 2)
        cv2.putText(annotated_bgr, "ego/yoksayilan bant", (10, min(line_y + 28, img_height - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (128, 128, 128), 2, cv2.LINE_AA)

    annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)

    # ----- İki sütunlu layout: solda görüntü, sağda özet tablo -----
    col1, col2 = st.columns([2, 1])

    with col1:
        st.subheader("📷 Tespit Sonucu")
        st.image(annotated_rgb, width='stretch')

    with col2:
        st.subheader(f"📋 Tespit Özeti: {len(detections)} nesne")

        if detections:
            # pandas DataFrame → daha okunabilir tablo
            df = pd.DataFrame([
                {
                    "Sınıf": d["class_name"],
                    "Güven": f"{d['confidence']:.2f}",
                    "Mesafe (m)": d["distance_m"] if d["distance_m"] is not None else "—",
                    "± (m)": d.get("uncertainty_m", "—") if d.get("uncertainty_m") is not None else "—"
                }
                for d in detections
            ])
            # En yakındaki nesne üstte → tehlike önceliği.
            # "Mesafe (m)" sütunu float ve "—" (str) karışık olabildiğinden doğrudan
            # sort_values TypeError verir. Sayısal yardımcı sütunla güvenli sırala.
            df["_sort"] = pd.to_numeric(df["Mesafe (m)"], errors="coerce")
            df = df.sort_values(by="_sort", ascending=True, na_position="last").drop(columns=["_sort"])
            st.dataframe(df, width='stretch', hide_index=True)

            # ----- Uyarı sistemi (basit ADAS davranışı) -----
            # 5 metreden yakın nesne varsa kırmızı alarm
            close_objects = [d for d in detections
                             if d["distance_m"] is not None and d["distance_m"] < 5.0]
            if close_objects:
                st.error(
                    f"⚠️ DİKKAT: {len(close_objects)} nesne 5 metreden yakın!"
                )

            # =========================================================
            # AŞAMA 2: İNTERAKTİF KALİBRASYON (sidebar'da açılmışsa)
            # =========================================================
            if cal_enabled:
                st.markdown("---")
                st.subheader("🎯 Kalibrasyon")
                st.markdown("Referans nesneyi seçin:")

                # Her tespiti seçenek olarak göster
                cal_options = {
                    f"{i+1}. {d['class_name']} (conf={d['confidence']:.2f}, "
                    f"bbox_h={d['bbox_height_px']}px)": i
                    for i, d in enumerate(detections)
                }

                selected = st.selectbox(
                    "Referans nesne:",
                    options=list(cal_options.keys())
                )

                if selected and st.button("🔧 Focal Length Hesapla"):
                    idx = cal_options[selected]
                    ref_det = detections[idx]

                    try:
                        # Ters formül: FL = (bbox_h × mesafe) / gerçek_yükseklik
                        new_fl = calibrate_focal_length(
                            bbox_height_px=ref_det["bbox_height_px"],
                            real_height_m=REAL_HEIGHTS.get(
                                ref_det["class_name"], 1.50
                            ),
                            known_distance_m=cal_real_distance
                        )

                        # Çözünürlük ölçeklemesini geri al (kullanıcı 1920 referanslı FL giriyor)
                        user_fl = new_fl * (1920 / img_width)

                        st.success(
                            f"✅ **Hesaplanan Focal Length: {user_fl:.0f} px**\n\n"
                            f"- Referans: {ref_det['class_name']} "
                            f"(bbox={ref_det['bbox_height_px']}px)\n"
                            f"- Bilinen mesafe: {cal_real_distance}m\n"
                            f"- Gerçek yükseklik: "
                            f"{REAL_HEIGHTS.get(ref_det['class_name'], 1.50)}m\n\n"
                            f"👆 Soldaki slider'ı **{user_fl:.0f}** değerine ayarlayın."
                        )
                    except ValueError as e:
                        st.error(f"Hata: {e}")
        else:
            st.info("Bu görüntüde hedef sınıflardan nesne tespit edilemedi.")

else:
    # Henüz dosya yüklenmedi → kullanıcıya yönlendirme
    st.info("👆 Yukarıdan bir dashcam görüntüsü yükleyerek başla.")
    st.markdown(
        "**Hızlı test için:** Google'da `dashcam highway` veya `dashcam city street` "
        "ara, bir görüntü kaydet ve yükle. Veya bir dashcam veri setinden örnek seç."
    )
