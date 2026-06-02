"""
detector.py
===========
YOLOv8 tabanlı nesne tespit modülü.

NEDEN YOLOv8?
-------------
- Tek aşamalı (single-shot) detector → real-time için yeterli (~30 FPS GPU'da)
- Ultralytics paketi pretrained ağırlıkları COCO veri seti üzerinde sağlıyor
- COCO'da zaten ihtiyacımız olan sınıflar var: person, car, truck, traffic light, bicycle, bus
- Transfer learning ile fine-tune ettik (COCO 7-sınıf subset + Roboflow dashcam, Colab T4)

CUSTOM TRAINING DURUMU:
-----------------------
- YOLO11m, 7 sınıf üzerinde fine-tune edildi (COCO subset + Roboflow dashcam, Colab T4).
- Eğitilmiş ağırlık: models/best.pt (mAP@0.5 = 0.555). Eğitim scripti: scripts/train.py.
- best.pt yoksa wrapper COCO-pretrained yolov8n.pt'ye düşer (app/streamlit_app.py).

NEDEN WRAPPER SINIFI (doğrudan YOLO kullanmıyoruz)?
---------------------------------------------------
- Streamlit ve mesafe modülü doğrudan Ultralytics API'sine bağımlı olmasın
- İleride model değişirse (YOLOv11, RT-DETR vs.) tek bir yerde güncellenir
- Single Responsibility: detector sadece tespit yapar, başka bir şey değil
"""

from ultralytics import YOLO
import numpy as np
from typing import List, Dict, Any


class ObjectDetector:
    """
    YOLOv8 inference wrapper.

    Görevi:
        1. Modeli yükle (pretrained veya custom)
        2. Tek bir frame üzerinde inference çalıştır
        3. Sonuçları standart dict listesi olarak döndür
    """

    # COCO'daki 80 sınıftan sadece dashcam senaryosunda anlamlı olanlar.
    # NEDEN FİLTRELEME? COCO'da kuş, kedi, sandviç vs. de var; bunlar dashcam'de
    # gürültü oluşturur ve mesafe hesabı için referans yüksekliğimiz yok.
    TARGET_CLASSES = {
        0: "person",        # yaya - en kritik tehlike
        1: "bicycle",       # bisiklet
        2: "car",           # otomobil
        3: "motorcycle",    # motosiklet
        5: "bus",           # otobüs
        7: "truck",         # kamyon
        9: "traffic light"  # trafik ışığı (kavşak farkındalığı için)
    }

    def __init__(self, model_path: str = "yolov8n.pt", conf_threshold: float = 0.4):
        """
        Detector'ı başlat.

        Args:
            model_path: Model dosyası yolu.
                "yolov8n.pt" → nano, ~6 MB, en hızlı, demo için ideal
                "yolov8s.pt" → small, ~22 MB, biraz daha doğru
                "yolov8m.pt" → medium, ~52 MB, yavaş ama doğru
                "models/best.pt" → custom training sonrası kendi modelimiz

                İlk çağrıda Ultralytics dosyayı otomatik indirir; internet gerek.

            conf_threshold: Confidence eşiği (0.0 - 1.0).
                Düşürürsen daha çok tespit ama false positive artar.
                Yükseltirsen daha az ama temiz tespit.
                0.4 demo için sweet spot.
        """
        self.model = YOLO(model_path)
        self.conf_threshold = conf_threshold

        # Aktif sınıf haritasını MODELDEN dinamik kur.
        # NEDEN? TARGET_CLASSES sabit COCO id'leri (0,1,2,3,5,7,9) içerir; bu yalnızca
        # COCO-pretrained model için doğrudur. Custom fine-tuned model (best.pt) ise
        # data.yaml sırasına göre 0..N id'leri kullanır. model.names her iki durumda da
        # {id: "person", ...} döndürür → hedef isimlerle eşleştirerek id'den bağımsız çalışırız.
        target_names = set(self.TARGET_CLASSES.values())
        self._active_classes = {
            class_id: name
            for class_id, name in self.model.names.items()
            if name in target_names
        }

    def detect(self, image: np.ndarray) -> List[Dict[str, Any]]:
        """
        Tek bir görüntü üzerinde nesne tespiti yap.

        Args:
            image: BGR formatında numpy array (OpenCV standart formatı).
                   PIL'den gelen RGB ise önce cv2.cvtColor ile çevir.

        Returns:
            Detection listesi. Her detection bir dict:
                {
                    "class_id": int,                    # COCO id
                    "class_name": str,                  # "person", "car" vs.
                    "confidence": float,                # 0.0 - 1.0
                    "bbox": (x1, y1, x2, y2),           # piksel koordinatları
                    "bbox_height_px": int               # mesafe hesabında kullanılır
                }

        NEDEN DICT LİSTESİ DÖNÜYORUZ?
            - JSON serialize edilebilir → Streamlit / API kolay tüketir
            - Mesafe modülü sadece bbox_height_px ve class_name'e bakar
            - Test yazmak kolay (dict karşılaştırması)
        """
        # verbose=False → terminale her frame için log basmasın (demo'da temiz kalsın)
        results = self.model(image, conf=self.conf_threshold, verbose=False)

        detections = []

        # YOLO sonucu birden fazla görüntü için liste döner; biz tek görüntü gönderdik → [0]
        for box in results[0].boxes:
            class_id = int(box.cls[0])

            # Yalnızca hedef sınıfları al (modelden dinamik kurulan _active_classes).
            if class_id not in self._active_classes:
                continue

            # box.xyxy → [[x1, y1, x2, y2]] formatında tensor; [0] ile içeri gir
            x1, y1, x2, y2 = box.xyxy[0].tolist()

            detections.append({
                "class_id": class_id,
                "class_name": self._active_classes[class_id],
                "confidence": float(box.conf[0]),
                "bbox": (int(x1), int(y1), int(x2), int(y2)),
                "bbox_height_px": int(y2 - y1),
                "bbox_width_px": int(x2 - x1)
            })

        return detections
          
        


if __name__ == "__main__":
    """
    Hızlı sanity check — bu dosyayı doğrudan çalıştırırsan:
        python -m src.detector

    'test.jpg' adında bir dashcam görüntüsü hazır olmalı.
    Google'da 'dashcam highway' ara, bir görüntü kaydet, projenin köküne 'test.jpg' adıyla koy.
    """
    import cv2
    import sys

    detector = ObjectDetector()
    img = cv2.imread("Test.jpg")
    if img is None:
        print("HATA: Test.jpg bulunamadı. Bir dashcam görüntüsü koy ve tekrar çalıştır.")
        sys.exit(1)

    results = detector.detect(img)
    print(f"Tespit edilen nesne sayısı: {len(results)}")
    for det in results:
        print(f"  - {det['class_name']:15s} conf={det['confidence']:.2f}  "
              f"height={det['bbox_height_px']}px")
