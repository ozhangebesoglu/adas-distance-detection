"""
merge_coco_dashcam.py
=====================
COCO128 subset'inden trafik-ilgili görüntüleri çeker ve
dashcam (maadaa.ai) verimizle birleştirir.

COCO SINIF ID DÖNÜŞÜMÜ:
    COCO ID    → Bizim ID    Sınıf
    ──────────────────────────────
    0 (person)     → 0       person
    1 (bicycle)    → 1       bicycle
    2 (car)        → 2       car
    5 (bus)        → 3       bus
    7 (truck)      → 4       truck

Diğer sınıflar atlanır.
"""

import os
import shutil
import glob
import random

# ============================================================
# Konfigürasyon
# ============================================================
COCO128_DIR = os.path.expanduser(
    "~/Sistem/Okul/DijitalGoruntu/datasets/coco128"
)
COCO_IMAGES = os.path.join(COCO128_DIR, "images", "train2017")
COCO_LABELS = os.path.join(COCO128_DIR, "labels", "train2017")

OUTPUT_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "data"
)

# COCO → Bizim sınıf ID eşlemesi
COCO_TO_OURS = {
    0: 0,   # person → person
    1: 1,   # bicycle → bicycle
    2: 2,   # car → car
    5: 3,   # bus → bus
    7: 4,   # truck → truck
}

# Hedef sınıf isimleri
CLASS_NAMES = ["person", "bicycle", "car", "bus", "truck"]

TRAIN_RATIO = 0.8


def filter_coco_labels(label_path: str) -> list:
    """
    COCO label dosyasından sadece trafik sınıflarını çeker
    ve bizim sınıf ID'lerine dönüştürür.
    """
    filtered = []
    with open(label_path) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            coco_id = int(parts[0])
            if coco_id in COCO_TO_OURS:
                our_id = COCO_TO_OURS[coco_id]
                # Koordinatları koru (zaten YOLO formatında)
                coords = " ".join(parts[1:5])
                filtered.append(f"{our_id} {coords}")
    return filtered


def main():
    print("=" * 60)
    print("COCO128 + Dashcam Birleştirme")
    print("=" * 60)

    # Mevcut dashcam verisini koru — sadece COCO ekle
    # Önce mevcut dosyaları say
    existing_train_imgs = glob.glob(os.path.join(OUTPUT_DIR, "images", "train", "*.jpg"))
    existing_val_imgs = glob.glob(os.path.join(OUTPUT_DIR, "images", "val", "*.jpg"))
    print(f"\nMevcut veri: {len(existing_train_imgs)} train + {len(existing_val_imgs)} val")

    # COCO128'den trafik sınıfı içeren görüntüleri bul
    coco_labels = sorted(glob.glob(os.path.join(COCO_LABELS, "*.txt")))
    traffic_images = []  # (img_path, filtered_lines)

    for label_path in coco_labels:
        filtered = filter_coco_labels(label_path)
        if filtered:  # Trafik nesnesi varsa
            basename = os.path.splitext(os.path.basename(label_path))[0]
            img_path = os.path.join(COCO_IMAGES, f"{basename}.jpg")
            if os.path.exists(img_path):
                traffic_images.append((img_path, basename, filtered))

    print(f"COCO128'de trafik sınıfı içeren görüntü: {len(traffic_images)}")

    # Train/val split
    random.seed(42)
    random.shuffle(traffic_images)
    split_idx = int(len(traffic_images) * TRAIN_RATIO)
    train_coco = traffic_images[:split_idx]
    val_coco = traffic_images[split_idx:]

    print(f"COCO Train: {len(train_coco)}, Val: {len(val_coco)}")

    # Kopyala
    total_objects = 0
    for split_name, split_data in [("train", train_coco), ("val", val_coco)]:
        for img_path, basename, lines in split_data:
            # "coco_" prefix ile isim çakışmasını önle
            safe_name = f"coco_{basename}"

            dst_img = os.path.join(OUTPUT_DIR, "images", split_name, f"{safe_name}.jpg")
            shutil.copy2(img_path, dst_img)

            dst_label = os.path.join(OUTPUT_DIR, "labels", split_name, f"{safe_name}.txt")
            with open(dst_label, "w") as f:
                f.write("\n".join(lines) + "\n")

            total_objects += len(lines)

    # Son durumu göster
    final_train = glob.glob(os.path.join(OUTPUT_DIR, "images", "train", "*.jpg"))
    final_val = glob.glob(os.path.join(OUTPUT_DIR, "images", "val", "*.jpg"))

    print(f"\n✅ Birleştirme tamamlandı!")
    print(f"   Toplam Train: {len(final_train)} görüntü")
    print(f"   Toplam Val: {len(final_val)} görüntü")
    print(f"   Eklenen COCO nesnesi: {total_objects}")

    # data.yaml güncelle
    data_yaml_path = os.path.join(OUTPUT_DIR, "data.yaml")
    data_yaml_content = f"""# ADAS Dashcam + COCO128 Birleşik Dataset
# Otomatik oluşturuldu: merge_coco_dashcam.py
# Kaynaklar: maadaa.ai dashcam + COCO128 trafik subset

path: {os.path.abspath(OUTPUT_DIR)}
train: images/train
val: images/val

nc: {len(CLASS_NAMES)}
names: {CLASS_NAMES}
"""
    with open(data_yaml_path, "w") as f:
        f.write(data_yaml_content)

    print(f"\n✅ data.yaml güncellendi")
    print(f"\n{'='*60}")
    print(f"Eğitimi başlatmak için: python scripts/train.py")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
