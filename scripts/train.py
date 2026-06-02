"""
train.py
========
YOLOv8 fine-tuning eğitim scripti.

NEDEN FİNE-TUNING (SÜR SIFIRDAN EĞİTİM DEĞİL)?
    - COCO pretrained YOLOv8n zaten genel nesne tanıma biliyor
    - Bizim verimiz az (~10 görüntü sample, tam versiyonda ~4.5k)
    - Transfer learning: önceki bilgiyi koru, dashcam senaryosuna adapte et
    - Sıfırdan eğitim binlerce görüntü ve GPU saatleri ister

YOLO EĞİTİM PARAMETRELERİ:
    epochs: Kaç tur eğitim (küçük dataset → fazla epoch aşırı öğrenmeye yol açar)
    imgsz: Görüntü boyutu (büyük → daha doğru ama daha yavaş)
    batch: Bir seferde işlenen görüntü sayısı (GPU belleğine bağlı)
    lr0: Başlangıç öğrenme oranı (fine-tune → düşük tutmak lazım)
    freeze: İlk N katmanı dondur (pretrained özellikleri koru)

EĞİTİM ÇIKTILARI:
    runs/detect/adas_yolo11m/
    ├── weights/
    │   ├── best.pt          # En iyi val mAP'lı model
    │   └── last.pt          # Son epoch modeli
    ├── results.csv          # Epoch bazlı metrikler
    ├── confusion_matrix.png # Karışıklık matrisi
    └── results.png          # Eğitim grafikleri (loss + mAP)
"""

import os
import sys
from pathlib import Path

# Proje kök dizinini ekle
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from ultralytics import YOLO


def main():
    print("=" * 60)
    print("ADAS — YOLOv8 Fine-Tuning Eğitimi")
    print("=" * 60)

    # data.yaml yolu
    data_yaml = os.path.join(project_root, "data", "data.yaml")
    if not os.path.exists(data_yaml):
        print("HATA: data/data.yaml bulunamadı!")
        print("Önce dataset'i hazırla: python scripts/prepare_dataset.py")
        sys.exit(1)

    # Pretrained model — YOLO11m (önceki nesil yolov8n'den belirgin daha doğru)
    model_path = "yolo11m.pt"
    print(f"\nTemel model: {model_path}")
    print(f"Dataset config: {data_yaml}")

    # Modeli yükle
    model = YOLO(model_path)

    # GPU varsa kullan (Colab T4 → device=0); yoksa CPU.
    import torch
    device = 0 if torch.cuda.is_available() else "cpu"

    # ============================================================
    # EĞİTİM KONFİGÜRASYONU (Colab T4 eğitimiyle aynı — bkz. docs/IMPLEMENTATION_PLAN.md)
    # ============================================================
    # NEDEN BU DEĞERLER?
    #   epochs=25: ~13k görüntülük birleşik veri → 25 epoch yeterli (overfit'ten kaçın).
    #   imgsz=640: YOLO standart boyutu.
    #   batch=16: T4 15.6GB VRAM'de yolo11m için güvenli.
    #   lr0=0.001: Fine-tune → düşük LR, COCO ağırlıklarını bozma.
    #   freeze=10: İlk 10 backbone katmanını dondur → stabil fine-tune.
    #   patience=8: 8 epoch iyileşme yoksa erken dur.
    #   cos_lr=True: Cosine LR scheduler → daha yumuşak yakınsama.
    #   optimizer="AdamW": Fine-tune için SGD'den iyi sonuç verdi.
    #   save_period=5: Her 5 epoch checkpoint (Colab runtime reset'ine karşı).
    #   ANTİ-PATTERN: augment=True KULLANILMAZ (predict moduna ait); augmentation
    #     YOLO'da otomatik aktif, mosaic/flipud/hsv_* ile ayarlanır.
    # ============================================================
    results = model.train(
        data=data_yaml,
        epochs=25,
        imgsz=640,
        batch=16,
        lr0=0.001,
        freeze=10,
        patience=8,
        cos_lr=True,
        optimizer="AdamW",
        pretrained=True,
        device=device,
        save_period=5,
        project=str(project_root / "runs" / "detect"),
        name="adas_yolo11m",
        exist_ok=True,
        plots=True,
        verbose=True,
    )

    print("\n" + "=" * 60)
    print("✅ Eğitim tamamlandı!")
    print("=" * 60)

    # En iyi model yolunu göster
    best_model = project_root / "runs" / "detect" / "adas_yolo11m" / "weights" / "best.pt"
    if best_model.exists():
        print(f"\n📦 En iyi model: {best_model}")
        print(f"\nStreamlit'te kullanmak için:")
        print(f"  ObjectDetector(model_path='{best_model}')")

    # Val metriklerini göster
    print(f"\n📊 Eğitim grafikleri:")
    results_dir = project_root / "runs" / "detect" / "adas_yolo11m"
    for f in ["results.png", "confusion_matrix.png", "P_curve.png", "R_curve.png"]:
        fpath = results_dir / f
        if fpath.exists():
            print(f"  ✓ {fpath}")

    print(f"\n📋 Tüm çıktılar: {results_dir}")


if __name__ == "__main__":
    main()
