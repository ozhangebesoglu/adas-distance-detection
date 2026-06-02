"""
prepare_dataset.py
==================
Kaggle dashcam dataset'ini YOLO eğitim formatına dönüştürür.

DÖNÜŞÜM SÜRECİ:
    1. JSON etiketlerini oku (maadaa.ai formatı: [[x1,y1],[x2,y2]])
    2. Dataset sınıflarını bizim TARGET_CLASSES'a eşle
    3. YOLO formatına çevir: class_id x_center y_center width height (normalized)
    4. %80 train / %20 val olarak böl
    5. data/images/ ve data/labels/ altına yerleştir

SINIF EŞLEMESİ:
    Dataset sınıfı     → Bizim sınıfımız   (ID)
    ─────────────────────────────────────────────
    Person             → person             (0)
    Bicycle            → bicycle            (1)
    Electricbicycle    → bicycle            (1)   ← en yakın eşleşme
    Car                → car                (2)
    Van                → car                (2)   ← van ≈ büyük araba
    Bus                → bus                (3)
    Truck              → truck              (4)
    Tricycle           → bicycle            (1)
    Others             → atlanır

YOLO FORMAT NEDİR?
    Her görüntü için aynı isimde .txt dosyası:
        class_id x_center y_center width height
    Tüm değerler [0, 1] aralığında normalize edilmiş:
        x_center = (x1 + x2) / 2 / image_width
        y_center = (y1 + y2) / 2 / image_height
        width = (x2 - x1) / image_width
        height = (y2 - y1) / image_height
"""

import json
import glob
import os
import shutil
import random

# ============================================================
# Konfigürasyon
# ============================================================
# Birden fazla dataset dizini — yeni dataset'ler buraya eklenir
DATASET_DIRS = [
    os.path.expanduser(
        "~/.cache/kagglehub/datasets/maadaaai/"
        "sunny-day-city-road-dash-cam-video-dataset/versions/1/"
        "Samples/Sunny Day City Road Dash Cam Video Dataset"
    ),
    os.path.expanduser(
        "~/.cache/kagglehub/datasets/maadaaai/"
        "cloudy-day-city-road-dash-cam-video-dataset/versions/1/"
        "Cloudy Day City Road Dash Cam Video Dataset_Samples"
    ),
]

OUTPUT_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "data"
)

# Train/val split oranı
TRAIN_RATIO = 0.8

# Sınıf eşlemesi: dataset label → (bizim_class_id, bizim_class_name)
# detector.py'daki TARGET_CLASSES ile uyumlu olmalı
CLASS_MAP = {
    "Person":          0,   # person
    "Bicycle":         1,   # bicycle
    "Electricbicycle": 1,   # bicycle (en yakın eşleşme)
    "Tricycle":        1,   # bicycle (üç tekerlekli ≈ bisiklet)
    "Car":             2,   # car
    "Van":             2,   # car (van ≈ büyük araba)
    "Bus":             3,   # bus
    "Truck":           4,   # truck
    # "Others" kasıtlı olarak atlanır — belirsiz sınıf
}

# YOLO data.yaml'daki sınıf isimleri (sıralı)
CLASS_NAMES = ["person", "bicycle", "car", "bus", "truck"]


def convert_annotation(json_path: str, img_width: int, img_height: int) -> list:
    """
    Tek bir JSON etiket dosyasını YOLO formatına çevir.

    Args:
        json_path: Etiket dosyası yolu
        img_width: Görüntü genişliği (piksel)
        img_height: Görüntü yüksekliği (piksel)

    Returns:
        YOLO satırları listesi: ["class_id x_c y_c w h", ...]
    """
    with open(json_path) as f:
        data = json.load(f)

    yolo_lines = []
    for obj in data["objects"]:
        label = obj["label"]

        # Eşlemede yoksa atla
        if label not in CLASS_MAP:
            continue

        class_id = CLASS_MAP[label]

        # Koordinatlar: [[x1, y1], [x2, y2]]
        x1, y1 = obj["coordinate"][0]
        x2, y2 = obj["coordinate"][1]

        # Sınır kontrolü (koordinatlar bazen taşabilir)
        x1 = max(0, min(x1, img_width))
        x2 = max(0, min(x2, img_width))
        y1 = max(0, min(y1, img_height))
        y2 = max(0, min(y2, img_height))

        # Geçersiz bbox kontrolü
        if x2 <= x1 or y2 <= y1:
            continue

        # YOLO normalizasyonu: center + size, [0, 1] aralığında
        x_center = ((x1 + x2) / 2) / img_width
        y_center = ((y1 + y2) / 2) / img_height
        width = (x2 - x1) / img_width
        height = (y2 - y1) / img_height

        yolo_lines.append(f"{class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}")

    return yolo_lines


def main():
    print("=" * 60)
    print("ADAS Dataset Hazırlama — Kaggle → YOLO Formatı")
    print("=" * 60)

    # Tüm dataset dizinlerinden JSON ve görüntüleri topla
    all_json_files = []       # (json_path, dataset_dir)
    all_orig_images = {}      # basename → full_path

    for dataset_dir in DATASET_DIRS:
        if not os.path.exists(dataset_dir):
            print(f"  ⚠ Atlanıyor (bulunamadı): {dataset_dir}")
            continue

        jsons = sorted(glob.glob(os.path.join(dataset_dir, "*.json")))
        imgs = glob.glob(os.path.join(dataset_dir, "*.jpg"))
        orig = {
            os.path.splitext(os.path.basename(p))[0]: p
            for p in imgs if "_effect" not in p
        }

        all_json_files.extend([(j, dataset_dir) for j in jsons])
        all_orig_images.update(orig)

        dirname = os.path.basename(dataset_dir)
        print(f"  📂 {dirname}: {len(jsons)} etiket, {len(orig)} görüntü")

    if not all_json_files:
        print("HATA: Hiçbir dataset dizininde JSON bulunamadı!")
        return

    print(f"\nToplam: {len(all_json_files)} etiket, {len(all_orig_images)} görüntü")

    # Train/val split (tüm dataset'ler birleştirilmiş)
    json_basenames = [os.path.splitext(os.path.basename(j))[0] for j, _ in all_json_files]
    random.seed(42)
    random.shuffle(json_basenames)

    split_idx = int(len(json_basenames) * TRAIN_RATIO)
    train_names = set(json_basenames[:split_idx])
    val_names = set(json_basenames[split_idx:])

    print(f"Train: {len(train_names)}, Val: {len(val_names)}")

    # Çıktı dizinlerini temizle ve yeniden oluştur
    for split_dir in ["train", "val"]:
        for sub in ["images", "labels"]:
            d = os.path.join(OUTPUT_DIR, sub, split_dir)
            # Eski dosyaları temizle
            if os.path.exists(d):
                for f in os.listdir(d):
                    os.remove(os.path.join(d, f))
            os.makedirs(d, exist_ok=True)

    # Dönüştür ve kopyala
    total_objects = 0
    for json_file, dataset_dir in all_json_files:
        basename = os.path.splitext(os.path.basename(json_file))[0]

        with open(json_file) as f:
            data = json.load(f)

        img_width = data["imageWidth"]
        img_height = data["imageHeight"]

        yolo_lines = convert_annotation(json_file, img_width, img_height)
        total_objects += len(yolo_lines)

        split = "train" if basename in train_names else "val"

        if basename in all_orig_images:
            src_img = all_orig_images[basename]
            dst_img = os.path.join(OUTPUT_DIR, "images", split, f"{basename}.jpg")
            shutil.copy2(src_img, dst_img)

        dst_label = os.path.join(OUTPUT_DIR, "labels", split, f"{basename}.txt")
        with open(dst_label, "w") as f:
            f.write("\n".join(yolo_lines) + "\n" if yolo_lines else "")

        print(f"  ✓ {basename}: {len(yolo_lines)} nesne → {split}")

    print(f"\nToplam dönüştürülen nesne: {total_objects}")

    # data.yaml oluştur
    data_yaml_path = os.path.join(OUTPUT_DIR, "data.yaml")
    data_yaml_content = f"""# ADAS Dashcam Dataset — YOLO eğitim konfigürasyonu
# Otomatik oluşturuldu: prepare_dataset.py tarafından
# Kaynaklar: maadaa.ai Sunny + Cloudy dashcam datasets

path: {os.path.abspath(OUTPUT_DIR)}
train: images/train
val: images/val

nc: {len(CLASS_NAMES)}
names: {CLASS_NAMES}
"""
    with open(data_yaml_path, "w") as f:
        f.write(data_yaml_content)

    print(f"\n✅ data.yaml oluşturuldu: {data_yaml_path}")
    print(f"\nSınıf eşlemesi:")
    for label, class_id in CLASS_MAP.items():
        print(f"  {label:20s} → {class_id} ({CLASS_NAMES[class_id]})")

    print(f"\n{'='*60}")
    print(f"Hazırlık tamamlandı! Eğitimi başlatmak için:")
    print(f"  python scripts/train.py")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()

