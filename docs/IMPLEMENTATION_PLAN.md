# ADAS Projesi — Uygulama Planı (YOLO11m + 7 sınıf + Açık tema UI)

> Karar özeti: **Model** YOLO11m · **Veri** COCO trafik subset + Roboflow dashcam (birleşik) · **Sınıf** 7 (person, bicycle, car, motorcycle, bus, truck, traffic light) · **UI** Streamlit açık/temiz tema (beyaz zemin, gri kart, mavi accent, gradient yok) · **Eğitim** Google Colab T4 GPU (colab-mcp ile).
>
> Detaylı API doğrulaması: `docs/pipeline_verification.md` (FiftyOne/Roboflow ajan raporu).

---

## Phase 0 — İzin Verilen API'ler (DOĞRULANDI, kaynaklı)

**Ultralytics YOLO11** (`docs.ultralytics.com/models/yolo11`, `/modes/train`, `/usage/cfg`)
- `yolo11{n,s,m,l,x}.pt` gerçek checkpoint'ler. `yolo11m.pt` = 20.1M param, 68 GFLOPs. v8.4.0+ (yerel 8.4.51 ✓).
- `model.train()` GEÇERLİ param: `data, epochs, imgsz, batch, lr0, freeze, patience, device, plots, cache, cos_lr, optimizer, pretrained, project, name`.
- **ANTİ-PATTERN:** `augment=True` train'de GEÇERSİZ (predict moduna ait). Augmentation YOLO'da otomatik aktif; `mosaic/flipud/hsv_*` ile kontrol edilir. Mevcut `scripts/train.py`'deki `augment=True` KALDIRILACAK.
- T4 GPU: `device=0`. best.pt 0..6 id'leri data.yaml sırasına göre üretir.

**FiftyOne** (`docs.voxel51.com` COCO zoo + export)
- `foz.load_zoo_dataset("coco-2017", split=..., classes=[...], only_matching=True, label_types=["detections"], max_samples=N)`.
- **ANTİ-PATTERN:** `only_matching=True` ZORUNLU — yoksa görüntüdeki 80 sınıfın hepsi label olarak gelir.
- `dataset.export(export_dir=..., dataset_type=fo.types.YOLOv5Dataset, classes=[...], split=...)` → label id'leri verilen `classes` sırasına göre; `data.yaml` otomatik.

**Roboflow** (`docs.roboflow.com/datasets/download-a-dataset`)
- `rf = Roboflow(api_key=...); rf.workspace(W).project(P).version(V).download("yolov8", location="./path")`.
- **ANTİ-PATTERN:** Roboflow `valid/` klasörü verir; Ultralytics `val/` bekler → rename gerek. Sınıf sırası dataset'e özgü → 7-sınıf sırasına remap gerek.
- API key ücretsiz: roboflow.com → Settings → API. **Dataset adı uydurulmayacak**; kullanıcı universe.roboflow.com'dan "traffic/dashcam detection" seçecek.

**Streamlit tema** (`docs.streamlit.io/.../config.toml#theme`)
- `[theme]` geçerli anahtar: `base, primaryColor, backgroundColor, secondaryBackgroundColor, textColor, font, borderColor, baseRadius, showWidgetBorder, dataframeHeaderBackgroundColor, linkColor`.
- `st.image(width='stretch')` ve `st.dataframe(width='stretch')` GEÇERLİ (default 'stretch'); `use_container_width` deprecated. Mevcut kullanım DOĞRU, dokunma.

---

## Phase 1 — 7-Sınıflı Veri Pipeline (Colab)

**Hedef sınıf sırası (her yerde aynı):** `["person","bicycle","car","motorcycle","bus","truck","traffic light"]` → id 0..6.

**Yapılacaklar:**
1. Colab'da kurulum hücresi: `!pip install -q ultralytics fiftyone roboflow opencv-python-headless`. Drive mount: `from google.colab import drive; drive.mount('/content/drive')` (best.pt + dataset kalıcılığı).
2. **COCO subset** (hacim): FiftyOne ile train+val çek, YOLOv5 formatında export. `classes` = 7 hedef, `only_matching=True`. Örnek: train `max_samples=3000`, val `max_samples=600`.
3. **Roboflow dashcam** (alan uyumu): Kullanıcı API key + dataset seçer. `download("yolov8")` → `valid/`→`val/` rename.
4. **Remap + merge** (`scripts/build_dataset.py` YENİDEN yazılacak — eski `merge_coco_dashcam.py` + `prepare_dataset.py` yerine):
   - Roboflow `data.yaml` sınıf isimlerini oku → her label `.txt` ilk sütununu `TARGET.index(name)` ile remap → hedef listede olmayan satırı atla.
   - COCO export zaten 0..6 sırasında (export `classes` ile garanti).
   - Hepsini `data/images/{train,val}` + `data/labels/{train,val}` altında birleştir, isim çakışması için kaynak prefix (`coco_`, `rf_`).
5. `data/data.yaml`: `nc: 7`, `names: [...7...]`, `path/train/val`.

**Doğrulama:**
- `python -c "import yaml; d=yaml.safe_load(open('data/data.yaml')); assert d['nc']==7 and len(d['names'])==7"`
- Rastgele 20 label dosyasında ilk sütun (class id) ∈ [0,6] — script sonunda histogram bas.
- Her sınıftan en az birkaç örnek var mı? Sınıf dağılım sayacı (özellikle `traffic light` ve `motorcycle` boş kalmasın — COCO bunları içerir).

**Anti-pattern guard:** FiftyOne export'ta `classes` parametresini ATLAMA (yoksa id sırası bozulur). Roboflow `valid/` rename'i unutma.

---

## Phase 2 — YOLO11m Fine-Tuning (Colab T4)

**Yapılacaklar:** Colab'da eğitim hücresi (`scripts/train.py` da senkron güncellenecek, ama eğitim Colab'da koşacak):
```python
from ultralytics import YOLO
model = YOLO("yolo11m.pt")
model.train(
    data="/content/drive/MyDrive/adas/data/data.yaml",
    epochs=50, imgsz=640, batch=16,        # OOM olursa batch=-1 (auto)
    lr0=0.001, freeze=10, patience=20,
    cos_lr=True, optimizer="AdamW",
    device=0, cache=True, plots=True,
    project="/content/drive/MyDrive/adas/runs", name="adas_yolo11m",
)
```
- Eğitim bitince `results.png`, `confusion_matrix.png`, val mAP'ı görüntüle (sunum için GERÇEK grafikler).
- `best.pt`'yi Drive'dan yerele indir → projede `models/best.pt`.

**Doğrulama:**
- `runs/.../results.csv` son satırda `metrics/mAP50(B)` ve `recall` — README hedefi mAP>0.60 ile karşılaştır, GERÇEK değeri raporla (şişirme yok).
- `confusion_matrix.png` ve `results.png` üretildi mi?
- best.pt `model.names` → 7 sınıf, sıra doğru mu?

**Anti-pattern guard:** `augment=True` KULLANMA. Drive mount etmeden eğitme (session reset = best.pt kaybı). CPU'da eğitme (`device=0` şart).

---

## Phase 3 — Kod Entegrasyonu (best.pt + 7 sınıf tutarlılığı)

**`src/detector.py`:**
- `TARGET_CLASSES` sabit COCO id'lerine bağımlılığı kaldır → `model.names`'ten DİNAMİK aktif-sınıf haritası kur. Böylece hem COCO pretrained (id 0,1,2,3,5,7,9) hem custom best.pt (id 0..6) doğru çalışır:
```python
def __init__(self, model_path="models/best.pt", conf_threshold=0.4):
    self.model = YOLO(model_path)
    self.conf_threshold = conf_threshold
    target_names = set(ObjectDetector.TARGET_CLASSES.values())
    self._active = {i:n for i,n in self.model.names.items() if n in target_names}
# detect(): `if class_id not in self._active: continue` ; class_name = self._active[class_id]
```
- Default model_path → eğitilmiş `models/best.pt` (yoksa fallback `yolov8n.pt`).

**`src/distance.py`:** `REAL_HEIGHTS` zaten 7 sınıfı içeriyor (motorcycle 1.10, traffic light 0.80) — değişiklik gerekmez, sadece sınıf isimlerinin data.yaml ile birebir aynı olduğunu doğrula.

**`app/streamlit_app.py`:** `load_detector()` → `models/best.pt`; varsa onu, yoksa pretrained'i yükle (try/except + st.info ile bilgilendir).

**Doğrulama:** `python -m src.detector` (Test.jpg) hem best.pt hem yolov8n.pt ile hatasız; tespit sınıf isimleri 7 hedefin içinde.

---

## Phase 4 — UI Yenileme (Açık/Temiz Tema)

**Yeni dosya `.streamlit/config.toml`:**
```toml
[theme]
base = "light"
primaryColor = "#1A73E8"
backgroundColor = "#FFFFFF"
secondaryBackgroundColor = "#F1F3F4"
textColor = "#1F1F1F"
font = "sans-serif"
baseRadius = "medium"
borderColor = "#DADCE0"
showWidgetBorder = true
```

**`app/streamlit_app.py` düzeltmeleri:**
1. **Sort bug (satır ~349):** `object` dtype + None → TypeError. Düzeltme:
```python
df["_s"] = pd.to_numeric(df["Mesafe (m)"], errors="coerce")
df = df.sort_values(by="_s", na_position="last").drop(columns=["_s"])
```
2. **Sidebar eskimiş metin (satır ~148):** `"Veri seti: BDD100K"` → `"Veri seti: COCO + Roboflow (7 sınıf, YOLO11m fine-tune)"`. Model satırını da `YOLO11m (fine-tuned)` yap.
3. **OpenCV renk kontrastı (açık zemin):** `draw_detections` color_map'i koyulaştır — car/truck/bus `(0,140,0)`, traffic light `(0,180,180)`, person `(0,0,220)`. (Görüntü RGB'ye çevrilip gösteriliyor; sorun renk değil açık zeminde kontrast.)
4. (Opsiyonel) Minimal kart CSS — `data-testid` kırılgan olduğu için sade tut, gerekmiyorsa ekleme.

**Doğrulama:** `streamlit run app/streamlit_app.py` → açık tema uygulanmış; None mesafeli görüntüde crash YOK; sidebar metni gerçeği yansıtıyor.

**Anti-pattern guard:** `width='stretch'`'i `use_container_width`'e ÇEVİRME (gereksiz, deprecated). Gradient EKLEME. `data-testid` CSS'e fazla yaslanma.

---

## Phase 5 — Doküman/Sunum Gerçekleriyle Güncelleme

- **`README.md`:** "Teknik Yığın" YOLO11m + COCO/Roboflow; "Değerlendirme Metrikleri" tablosuna Phase 2'den GERÇEK mAP/recall yaz; `notebooks/training.ipynb` atfını kaldır (klasör boş) veya gerçek Colab linki ekle; klasör yapısını güncelle (models/best.pt, .streamlit/, scripts/build_dataset.py).
- **`scripts/generate_presentation.py`:** Hardcoded sonuçları (`"8 nesne"`, `"0.71 güven"`, `"< 3m hata"`) GERÇEK eğitim çıktısıyla değiştir; veri seti slaytını 7 sınıf + gerçek görüntü sayısıyla güncelle; "Sınırlamalar" slaytında gerçek mAP'ı dürüstçe belirt.
- Eski `scripts/prepare_dataset.py` ve `merge_coco_dashcam.py` → yeni `build_dataset.py` ile değiştirildiğini README'de not düş (veya arşivle).

**Doğrulama:** README'deki her sayısal iddia `runs/.../results.csv` veya gerçek veri sayımıyla eşleşiyor (şişirilmiş iddia yok).

---

## Phase 6 — Bütünsel Doğrulama (gerçekler ile)

1. `python -c "import yaml,os; d=yaml.safe_load(open('data/data.yaml')); print(d['nc'], len(os.listdir('data/images/train')), len(os.listdir('data/images/val')))"` → 7 + gerçek sayılar.
2. `python -m src.detector` ve `python -m src.distance` → hatasız.
3. `streamlit run app/streamlit_app.py` → açık tema, best.pt yükleniyor, None-mesafe crash yok.
4. Eğitim grafikleri (results.png, confusion_matrix) mevcut; mAP gerçeği raporlandı.
5. `python scripts/generate_presentation.py` → sunum gerçek değerlerle üretiliyor.
6. Grep ile anti-pattern taraması: `grep -rn "augment=True\|BDD100K\|use_container_width" .` → beklenen sadece açıklayıcı/temizlenmiş yerler.

---

## Uygulama Sırası ve Bağımlılıklar
- Phase 1 → 2 (veri olmadan eğitim yok). Bunlar **Colab'da** (colab-mcp ile hücre çalıştırarak).
- Phase 3 → 4 → 5 **yerelde** (best.pt indirildikten sonra).
- Phase 6 hepsinden sonra.
- Roboflow API key + dataset seçimi Phase 1'de KULLANICIDAN alınacak (uydurma yok).
