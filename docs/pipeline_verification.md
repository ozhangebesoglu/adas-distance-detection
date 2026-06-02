# Veri Toplama Pipeline Doğrulama Raporu

## Danışılan Kaynaklar

| Kaynak | URL |
|--------|-----|
| FiftyOne COCO-2017 Zoo Docs | https://docs.voxel51.com/dataset_zoo/datasets/coco_2017.html |
| FiftyOne COCO Integration Guide | https://github.com/voxel51/fiftyone/blob/develop/docs/source/integrations/coco.md |
| FiftyOne Export Datasets Guide | https://github.com/voxel51/fiftyone/blob/develop/docs/source/user_guide/export_datasets.md |
| FiftyOne YOLOv8 Tutorial | https://github.com/voxel51/fiftyone/blob/develop/docs/source/tutorials/yolov8.ipynb |
| FiftyOne Install Troubleshooting | https://github.com/voxel51/fiftyone/blob/develop/docs/source/installation/troubleshooting.md |
| Roboflow Download Dataset | https://docs.roboflow.com/datasets/download-a-dataset |
| Roboflow REST API Export | https://docs.roboflow.com/developer/rest-api/export-data |
| Roboflow Universe Download | https://docs.roboflow.com/universe/download-a-universe-dataset |

---

## 1. FiftyOne ile COCO-2017 Subset İndirme

### Tam İmza (doğrulandı)

```python
import fiftyone as fo
import fiftyone.zoo as foz

dataset = foz.load_zoo_dataset(
    "coco-2017",
    split="train",               # "train" | "validation" | "test"
    label_types=["detections"],  # varsayılan sadece "detections"; ["detections","segmentations"] de olur
    classes=["person", "bicycle", "car", "motorcycle", "bus", "truck", "traffic light"],
    max_samples=20000,
    shuffle=True,
)
```

### `classes` Filtresi Nasıl Çalışır (doğrulandı — resmi dok)

- `classes` parametresi verildiğinde: **en az bir** belirtilen sınıfı içeren görüntüler yüklenir.
- Önceliklendirme: önce **tüm** istenen sınıfları içeren görüntüler, sonra en az birini içerenler.
- `max_samples` sayısına ulaşılacak kadar örnek bulunamazsa mevcut kadarı yüklenir.
- `only_matching=True` eklersen: bir görüntüdeki sadece `classes` listesindeki label'lar yüklenir (diğerleri atlanır). **Bu parametre bizim için kritik** — yoksa görüntüde bisiklet var diye kişi labelları da gelir.

```python
dataset = foz.load_zoo_dataset(
    "coco-2017",
    split="train",
    label_types=["detections"],
    classes=["person", "bicycle", "car", "motorcycle", "bus", "truck", "traffic light"],
    max_samples=20000,
    only_matching=True,   # SADECE bu 7 sınıfın labelları yüklensin
    shuffle=True,
)
```

### `label_types` Seçenekleri (doğrulandı)

- `"detections"` (bounding box) — bizim ihtiyacımız bu
- `"segmentations"` (instance seg)
- İkisi birden: `["detections", "segmentations"]`
- Varsayılan: sadece `"detections"`

---

## 2. FiftyOne → YOLOv5/YOLO Format Export

### Tam İmza (doğrulandı)

```python
import fiftyone as fo

CLASSES = ["person", "bicycle", "car", "motorcycle", "bus", "truck", "traffic light"]
EXPORT_DIR = "/content/data"

for split in ["train", "val"]:
    split_view = dataset.match_tags(split)
    split_view.export(
        export_dir=EXPORT_DIR,
        dataset_type=fo.types.YOLOv5Dataset,
        label_field="ground_truth",   # COCO zoo'dan yüklenen label field adı
        split=split,
        classes=CLASSES,
    )
```

### Label ID Sıralaması (doğrulandı)

- Export sırasında verilen `classes` listesinin **sırasına** göre id atanır.
- `classes[0]` → id 0, `classes[1]` → id 1, ..., `classes[6]` → id 6.
- Bu nedenle listeyi tam olarak `["person","bicycle","car","motorcycle","bus","truck","traffic light"]` sırasıyla vermek zorunlu.

### data.yaml Otomatik Üretimi

- `fo.types.YOLOv5Dataset` export yaptığında `EXPORT_DIR/dataset.yaml` **otomatik oluşturulur**.
- İçeriği: `path`, `train`, `val`, `nc`, `names` alanlarını içerir.
- **UYARI**: Otomatik üretilen yaml'da `path` ve split path'leri mutlaka kontrol et; Colab ortamında `/content/data` ile eşleştiğinden emin ol.

### Çıktı Klasör Yapısı

```
EXPORT_DIR/
├── images/
│   ├── train/
│   └── val/
├── labels/
│   ├── train/
│   └── val/
└── dataset.yaml
```

Bu yapı projenin `data/images/{train,val}` + `data/labels/{train,val}` hedefiyle **uyumlu**.

---

## 3. Colab'da FiftyOne Kurulumu

### Standart Kurulum (doğrulandı)

```python
!pip install fiftyone
```

### Bilinen Tuzaklar

- **MongoDB**: FiftyOne kendi embedded MongoDB'sini kullanır; Colab'da MongoDB binary indirilir (~300MB). İlk `import fiftyone` yavaş olabilir.
- **opencv çakışması**: Colab'da zaten `opencv-python-headless` yüklüdür. FiftyOne `opencv-python` kurmaya çalışırsa çakışma olabilir. Çözüm:
  ```python
  !pip install fiftyone opencv-python-headless
  ```
  veya
  ```python
  !pip install fiftyone
  !pip install --upgrade opencv-python-headless
  ```
- **Runtime restart**: Kurulumdan sonra Colab runtime'ı yeniden başlatmak gerekebilir (özellikle kaynak önerisi git clone kurulumunda kesin gerekiyor).
- **T4 spesifik sorun**: Resmi dokümanda T4'e özgü bir kısıtlama belirtilmemiştir. Colab Free tier disk kotası (15-20GB) dikkat edilmeli; COCO train seti 18GB'dır, subset indirme bu sorunu çözer.
- **Headless ortam**: `fo.launch_app()` Colab'da iframe ile çalışır; pipeline'da `launch_app` kullanmıyoruz, sorun yok.

---

## 4. Roboflow Python API

### Tam İmza (doğrulandı)

```python
from roboflow import Roboflow

rf = Roboflow(api_key="YOUR_API_KEY")

# Yöntem 1: Kısa (workspace adı genellikle username)
project = rf.workspace("WORKSPACE_SLUG").project("PROJECT_SLUG")
dataset = project.version(1).download("yolov8")

# Yöntem 2: location parametresiyle
dataset = project.version(1).download(model_format="yolov8", location="./rf_dataset")
```

### Desteklenen Format Stringleri

- `"yolov8"` — Ultralytics YOLOv8 (bizim için tercih)
- `"yolov5"` — YOLOv5
- `"yolov11"` — YOLOv11 (aynı format, farklı isim; `"yolov8"` ile yapısal fark yok)

### İndirilen Klasör Yapısı (doğrulandı)

```
PROJECT_SLUG-V/          # proje adı + versiyon numarası
├── train/
│   ├── images/
│   └── labels/
├── valid/
│   ├── images/
│   └── labels/
├── test/                # varsa
│   ├── images/
│   └── labels/
├── data.yaml
└── README.roboflow.txt
```

**NOT**: Roboflow `valid/` kullanır, Ultralytics `val/` bekler. Merge script'te bu rename edilmeli.

### API Key Nereden Alınır (doğrulandı — ücretsiz)

1. https://roboflow.com → Ücretsiz kayıt
2. Settings → Roboflow API → Private API Key
3. Universe dataseti indirmek için aynı key yeterli (herkese açık datasetler için ücretsiz).

### İyi Bilinen Ücretsiz Dashcam/Trafik Datasetleri (Roboflow Universe)

Resmi dokümanda spesifik dataset adı belirtilmemiştir. Kullanıcı kendi seçmeli. Arama için:
- https://universe.roboflow.com → arama: "traffic detection", "dashcam", "vehicle detection"
- Önerilen filtre: YOLOv8 destekli + 7+ sınıf + 1000+ görüntü

---

## 5. Sınıf ID Hizalama Problemi ve Çözümü

### Problem

Roboflow dataseti kendi `data.yaml`'ında farklı bir sınıf sırası içerir. Örnek:

```yaml
# Roboflow data.yaml (örnek)
names: [car, person, truck, bicycle, bus, motorcycle, traffic light]
# id:    0    1       2      3        4    5            6
```

Bizim hedef sıramız:
```yaml
names: [person, bicycle, car, motorcycle, bus, truck, traffic light]
# id:    0       1        2    3           4    5       6
```

### Pratik Çözüm: Label Dosyalarını Remap Et

```python
import os
from pathlib import Path

# Roboflow'dan gelen data.yaml'daki sınıf sırası
RF_CLASSES = ["car", "person", "truck", "bicycle", "bus", "motorcycle", "traffic light"]  # ÖRNEKTİR

# Hedef sıramız
TARGET_CLASSES = ["person", "bicycle", "car", "motorcycle", "bus", "truck", "traffic light"]

# Remap tablosu: rf_id -> target_id
remap = {}
for rf_id, name in enumerate(RF_CLASSES):
    if name in TARGET_CLASSES:
        remap[rf_id] = TARGET_CLASSES.index(name)
    # else: bu sınıf bizim 7'de yok, satır silinecek

def remap_label_file(src_path: Path, dst_path: Path, remap: dict):
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    with open(src_path) as f:
        lines = f.readlines()
    out = []
    for line in lines:
        parts = line.strip().split()
        if not parts:
            continue
        old_id = int(parts[0])
        if old_id not in remap:
            continue  # bu sınıf hedef listede yok, atla
        new_id = remap[old_id]
        out.append(f"{new_id} {' '.join(parts[1:])}\n")
    with open(dst_path, "w") as f:
        f.writelines(out)

# Tüm label dosyalarını işle
rf_labels_dir = Path("./rf_dataset/train/labels")
dst_labels_dir = Path("./data/labels/train")

for label_file in rf_labels_dir.glob("*.txt"):
    remap_label_file(label_file, dst_labels_dir / label_file.name, remap)
```

**Kritik Adım**: `remap` tablosu için önce Roboflow `data.yaml`'ını oku, sonra `RF_CLASSES` listesini doldur.

---

## 6. Birleşik data.yaml ve Train/Val Split

### data.yaml Formatı (doğrulandı — Ultralytics/YOLOv8 uyumlu)

```yaml
path: /content/data
train: images/train
val: images/val

nc: 7
names:
  0: person
  1: bicycle
  2: car
  3: motorcycle
  4: bus
  5: truck
  6: traffic light
```

### Train/Val Split Stratejisi

COCO subset → FiftyOne export zaten train/val split yapıyor (COCO'nun kendi split'leri).
Roboflow dataseti kendi train/valid split'ini getiriyor.

Birleştirme için önerilen akış:

```python
import shutil
from pathlib import Path

def merge_split(src_images, src_labels, dst_images, dst_labels, prefix="rf_"):
    """src'deki tüm görüntü/label'ları dst'ye kopyala, çakışma için prefix ekle."""
    for img in Path(src_images).glob("*.*"):
        shutil.copy(img, Path(dst_images) / (prefix + img.name))
    for lbl in Path(src_labels).glob("*.txt"):
        shutil.copy(lbl, Path(dst_labels) / (prefix + lbl.name))

# Roboflow train → data/images/train
merge_split("rf_dataset/train/images", "rf_dataset/train/labels",
            "data/images/train", "data/labels/train")

# Roboflow valid → data/images/val
merge_split("rf_dataset/valid/images", "rf_dataset/valid/labels",
            "data/images/val", "data/labels/val")
```

---

## Güven Notu ve Boşluklar

| Madde | Güven | Not |
|-------|-------|-----|
| `load_zoo_dataset` imzası | **Yüksek** | Resmi FiftyOne dok + çoklu kod örneği doğrulandı |
| `classes` filtre davranışı (en az bir) | **Yüksek** | Resmi parameter doc doğrulandı |
| `only_matching` parametresi | **Yüksek** | Resmi parameter doc doğrulandı |
| YOLOv5Dataset export imzası | **Yüksek** | Birden fazla resmi tutorial ile doğrulandı |
| Export'ta classes sırası = label id | **Yüksek** | Resmi dok + tutorial kodu doğrulandı |
| data.yaml otomatik üretimi | **Yüksek** | Export guide'da açıkça belirtildi |
| Roboflow `rf.workspace().project().version().download()` | **Yüksek** | Resmi REST API + Python SDK dok doğrulandı |
| Roboflow klasör yapısı (`valid/` adı) | **Orta** | Roboflow dok'ta açıkça gösterilmedi; `valid/` adı Roboflow'un bilinen standardı ama doküman bu sohbette JS-render nedeniyle tam parse edilemedi |
| Colab T4 FiftyOne özgün sorunlar | **Orta** | Resmi "Colab ortamı" sayfası 404 verdi; opencv/mongodb bilinen pratik sorunlardır ama resmi Colab-spesifik sayfa doğrulanamadı |
| Ücretsiz dashcam Roboflow dataseti adı | **Belirtilmedi** | Uydurma yapılmadı; kullanıcı Universe'de arama yapmalı |

### Açık Kalan Sorular

1. FiftyOne'ın COCO zoo'dan yüklediği label field adı: `"ground_truth"` mi `"detections"` mi? → `dataset.get_field_schema()` ile kontrol et.
2. Roboflow `valid/` vs `val/` klasör adı: indirdikten sonra `os.listdir()` ile doğrula.
3. FiftyOne COCO indirmesi için ek bağımlılık: `!pip install fiftyone pycocotools` gerekebilir.
