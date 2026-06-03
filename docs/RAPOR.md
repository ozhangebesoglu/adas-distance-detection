# Filo Aracı Kamerası için Nesne Tespiti ve Monoküler Mesafe Tahmini

**Ders:** Dijital Görüntü Çözümleme · 2025–2026 Bahar Yarıyılı
**Kurum:** Mersin Üniversitesi, Erdemli Uygulamalı Teknoloji ve İşletmecilik Yüksekokulu (UTBYO) — Bilişim Sistemleri ve Teknolojileri
**Ekip:** Özhan Gebeşoğlu (23430070056), Seyit Can Göroğlu (23430070044)
**Lisans:** GPL-3.0
**Teknik yığın:** YOLO11m · pinhole monoküler mesafe modeli · Streamlit

---

## Özet

Bu çalışma, filo araçlarına takılan bir gösterge paneli kamerası (dashcam) görüntüsünden, sürücü destek sistemleri (ADAS) için iki temel bilgiyi tek bir boru hattında üretmektedir: (1) yol sahnesindeki nesnelerin tespiti ve (2) bu nesnelerin kameraya olan monoküler mesafesi. GPS tabanlı filo takibi aracın *nerede* olduğunu bilse de, aracın çevresindeki yaya, taşıt ve trafik ışığının *yakınlığını* bilemez; bu boşluk çalışmanın çıkış noktasıdır.

Tespit modeli olarak YOLO11m, COCO ön-eğitimli ağırlıklardan başlatılarak iki turlu bir transfer öğrenme protokolüyle eğitilmiştir. Yalnızca COCO trafik alt kümesiyle yapılan ilk turda mAP@0.5 = 0,555 elde edilirken; COCO ve Roboflow dashcam veri setlerinin birleştirildiği ikinci turda model **mAP@0.5 = 0,584** ve **kesinlik (precision) = 0,760** değerlerine ulaşmıştır. Mesafe tahmini, delikli iğne (pinhole) kamera modeline dayanan ve çözünürlüğe duyarlı odak uzaklığı ölçeklemesi içeren bir formülle yapılmış; KITTI yer-gerçeği (ground truth) veri setiyle uçtan uca doğrulanmıştır. 30 m menzil içinde ortalama mutlak hata (MAE) ≈ **0,60 m** ile hedeflenen 3 m'nin oldukça altında kalınmıştır. Ayrıca dashcam'in kendi kaputunu yakın bir araç sanmasından doğan sahte uyarılar, arayüze eklenen bir ROI filtresiyle giderilmiştir.

Çalışma; sınıf dengesizliği, düşük duyarlılık (recall ≈ 0,50) ve uzak nesnelerde pinhole modelinin hassasiyet kaybı gibi sınırlamaları dürüstçe raporlamakta ve gelecek çalışmalar için somut yönler önermektedir.

---

## 1. Giriş

### 1.1 Problem Tanımı

Filo araç takip sistemlerinde GPS, konum ve hız bilgisini güvenilir biçimde sağlar; ancak aracın anlık çevresine dair hiçbir bağlam sunmaz. Sürücü güvenliği ve ADAS senaryoları açısından kritik olan soru ise konumdan çok yakınlıktır: *Önümde bir yaya var mı? Ne kadar yakın? Frene basmam gerekir mi?* Tek bir gösterge paneli kamerasından bu soruyu yanıtlamak, ek donanım (radar, LiDAR, stereo kamera) gerektirmeden mevcut filo altyapısına entegre edilebilir, düşük maliyetli bir çözüm vaat eder.

Bu projede tek bir RGB dashcam görüntüsünden üç çıktı üretilmektedir:

- **Nesne tespiti:** Yol sahnesindeki 7 hedef sınıfın (yaya, bisiklet, otomobil, motosiklet, otobüs, kamyon, trafik ışığı) konumlandırılması.
- **Monoküler mesafe:** Tespit edilen her nesnenin kameraya olan mesafesinin, tek görüntüden geometrik olarak kestirilmesi.
- **Yakınlık uyarısı:** 5 m'den daha yakın nesneler için arayüzde görsel uyarı.

### 1.2 Kapsam ve Katkılar

Çalışmanın başlıca katkıları şunlardır:

1. COCO ve Roboflow kaynaklı iki ayrı veri setinin tek bir 7-sınıflı şemaya eşlenmesi ve birleştirilmesi (toplam 11.238 eğitim / 1.682 doğrulama görüntüsü).
2. COCO ön-eğitiminden başlayan, iki turlu bir transfer öğrenme protokolüyle eğitilen ve ölçülebilir biçimde iyileşen bir YOLO11m tespit modeli.
3. Çözünürlüğe duyarlı odak uzaklığı ölçeklemesi, kutu en–boy oranından adaptif gerçek-yükseklik kestirimi ve belirsizlik hesabı içeren bir pinhole mesafe modülü.
4. KITTI yer-gerçeği etiketleriyle yapılan, kamera kalibrasyonunun mesafe doğruluğundaki kritik rolünü ortaya koyan uçtan uca doğrulama.
5. Dashcam'e özgü "ego araç (kaput)" yanlış pozitif probleminin pratik bir ROI filtresiyle çözülmesi.

---

## 2. Arka Plan

**Nesne tespiti ve YOLO.** Redmon ve arkadaşlarının önerdiği YOLO (You Only Look Once) ailesi, tespiti tek bir ileri geçişte regresyon problemi olarak ele alarak gerçek zamanlı çalışmaya olanak tanır. Bu çalışmada kullanılan YOLO11m, Ultralytics tarafından geliştirilen güncel sürümün orta boy varyantı olup hız ile doğruluk arasında dengeli bir noktada konumlanır.

**Pinhole kamera modeli.** Tek görüntüden mesafe kestirimi, klasik delikli iğne (pinhole) kamera geometrisine dayanır (Hartley ve Zisserman). Nesnenin gerçek dünyadaki yüksekliği biliniyorsa, görüntü düzlemindeki piksel yüksekliği ile odak uzaklığı arasındaki benzer üçgen ilişkisi mesafeyi verir. Yöntem tek kamerayla çalışması açısından ekonomik; ancak gerçek yükseklik varsayımına ve doğru kalibrasyona bağımlı olması açısından sınırlıdır.

---

## 3. Sistem Mimarisi

Sistem, tek sorumluluk ilkesine uygun üç ana bileşenden oluşur.

### 3.1 `ObjectDetector` — YOLO11m Sarmalayıcısı

Tespitten yalnızca bu bileşen sorumludur. Sınıf eşlemesi `model.names` üzerinden **dinamik** olarak kurulur; böylece özel eğitilmiş `best.pt` (0–6 indeksli 7 sınıf) ile COCO ön-eğitimli bir model arasında kod değişmeden uyum sağlanır. Bu tasarım, modelin değiştirilebilirliğini garanti eder.

### 3.2 `distance.py` — Monoküler Mesafe Modülü

Pinhole modeline dayanan mesafe kestirimi dört aşamada yapılır:

1. **Çözünürlüğe duyarlı odak uzaklığı ölçeklemesi:** Odak uzaklığı 1920 px referans genişliğine göre ölçeklenir; farklı çözünürlükteki girdilerde tutarlılık korunur.
2. **İnteraktif kalibrasyon:** Kameraya özgü odak uzaklığının kullanıcı tarafından ayarlanabilmesi.
3. **Adaptif gerçek-yükseklik:** Sınıfın varsayılan gerçek yüksekliği, sınırlayıcı kutunun en–boy oranına göre uyarlanır.
4. **Belirsizlik hesabı:** Tahmin güvenine bağlı bir hata payı üretilir.

### 3.3 `streamlit_app.py` — Arayüz

Açık ve sade bir tema (beyaz zemin, mavi vurgu, gradyan yok) ile tasarlanmış arayüz; `best.pt` modelini otomatik yükler, ego-araç ROI filtresini uygular, tespit edilen nesneleri ve mesafelerini bir tabloda listeler ve 5 m'den yakın nesneler için görsel uyarı verir.

---

## 4. Monoküler Mesafe Tahmini (Pinhole)

Mesafe, aşağıdaki benzer üçgen bağıntısıyla hesaplanır:

```
mesafe = (gerçek_yükseklik × odak_uzaklığı_piksel) / bbox_piksel_yüksekliği
```

Tahmin belirsizliği ise nesnenin tespit güvenine bağlanır:

```
± hata = (1 − güven) × mesafe × 0,3
```

Yani modelin daha az emin olduğu (düşük güvenli) tespitlerde hata payı genişler. Sınıf bazlı varsayılan gerçek yükseklikler aşağıdaki gibidir:

| Sınıf | Varsayılan gerçek yükseklik (m) |
|---|---|
| person (yaya) | 1,70 |
| bicycle (bisiklet) | 1,20 |
| car (otomobil) | 1,50 |
| motorcycle (motosiklet) | 1,10 |
| bus (otobüs) | 3,20 |
| truck (kamyon) | 3,00 |
| traffic light (trafik ışığı) | 0,80 |

---

## 5. Veri Seti

Eğitim verisi iki bağımsız kaynaktan derlenmiş ve ortak bir 7-sınıflı şemaya indirgenmiştir.

- **Kaynak 1 — COCO-2017 trafik alt kümesi.** FiftyOne aracıyla COCO-2017'den yalnızca 7 hedef sınıf süzülerek 2.500 eğitim / 500 doğrulama görüntüsü hazırlanmıştır.
- **Kaynak 2 — Roboflow Universe dashcam veri seti.** `woxsen-university-sg474/adas-qcgfg` (v2) veri seti 7-sınıflı şemaya yeniden eşlenmiş; hedef dışı sınıflar (animal, autorickshaw, rider, traffic sign, train vb.) atılmıştır.

Birleştirilmiş veri seti **11.238 eğitim / 1.682 doğrulama** görüntüsü içermektedir. Sınıfların kutu (bounding box) sayısı bazında dağılımı aşağıdaki gibidir:

| Sınıf | Kutu sayısı |
|---|---:|
| person | 28.597 |
| motorcycle | 17.007 |
| car | 14.433 |
| truck | 6.284 |
| bus | 2.762 |
| bicycle | 1.058 |
| traffic light | 978 |

> **Not (sınırlama):** Dağılım belirgin biçimde dengesizdir. `person` ve `motorcycle` sınıfları baskınken, `bicycle` ve `traffic light` örnek sayısı bakımından oldukça düşüktür. Bu dengesizlik, ileride görüleceği üzere az örnekli sınıflarda doğrudan başarımı düşürmektedir.

---

## 6. Model Eğitimi

### 6.1 Eğitim Konfigürasyonu

Eğitimler Google Colab ortamında T4 GPU üzerinde gerçekleştirilmiştir.

| Parametre | Değer |
|---|---|
| Model | YOLO11m (20,06M parametre, 68,2 GFLOPs) |
| Optimizatör | AdamW |
| Başlangıç öğrenme oranı (lr0) | 0,001 |
| Öğrenme oranı planı | Kosinüs (cos_lr) |
| Dondurulan katman | İlk 10 katman (freeze=10) |
| Görüntü boyutu | 640 |
| Yığın boyutu (batch) | 16 |
| Başlatma | COCO ön-eğitimli ağırlıklar (643/649 katman aktarıldı) |

### 6.2 İki Turlu Eğitim

Model, önce yalnızca COCO ile, ardından birleşik veri setiyle olmak üzere iki turda eğitilmiştir:

| Tur | Veri | Epok | mAP@0.5 | mAP@0.5:0.95 | Precision | Recall |
|---|---|---|---|---|---|---|
| 1 | Yalnız COCO (≈3.000) | 50 (en iyi: ep26) | 0,555 | 0,344 | 0,617 | 0,542 |
| 2 | COCO + Roboflow (≈13.000) | 20 (en iyi: ep17) | **0,584** | **0,379** | **0,760** | 0,502 |

İkinci tur, kesinliği belirgin biçimde yükseltmiştir (0,617 → 0,760); bu, modelin **daha az yanlış tespit** yaptığı anlamına gelir. Buna karşılık duyarlılık (recall) bir miktar gerilemiştir (0,542 → 0,502). Referans noktası olarak, proje öncesinde yalnızca 89 görüntüyle yapılan naif denemede mAP@0.5 ≈ 0,087 idi; nihai model bu değere göre yaklaşık **6,7 kat** iyileşme sağlamıştır.

### 6.3 Eğitim Eğrileri

![Şekil 1 — Eğitim ve doğrulama eğrileri](results.png)

> **Şekil 1.** İkinci tur eğitimine (20 epok) ait eğitim/doğrulama kayıp eğrileri (box, cls, dfl) ve metrik eğrileri (precision, recall, mAP@0.5, mAP@0.5:0.95).

Şekil 1 incelendiğinde, hem eğitim hem doğrulama kayıplarının (box/cls/dfl) tüm epoklar boyunca tutarlı biçimde azaldığı görülür. Doğrulama kayıplarının eğitim kayıplarını yakından izlemesi, **belirgin bir aşırı öğrenme (overfitting) yaşanmadığını** gösterir. Metrik tarafında kesinlik eğrisi gürültülü olmakla birlikte ~0,76 düzeyine tırmanır; duyarlılık ~0,50 civarında platoya oturur; mAP@0.5 = 0,584 ve mAP@0.5:0.95 = 0,379 ile sonlanır. Eğrilerin son epoklarda hâlâ hafif yükseliş eğiliminde olması, daha uzun eğitimle marjinal kazanım elde edilebileceğine işaret etmektedir.

### 6.4 Karışıklık Matrisi Analizi

![Şekil 2 — Karışıklık matrisi](confusion_matrix.png)

> **Şekil 2.** Doğrulama kümesi üzerindeki karışıklık matrisi (satırlar: tahmin, sütunlar: gerçek).

Şekil 2'deki köşegen, `person` (2155), `motorcycle` (1042), `car` (711) ve `truck` (484) sınıflarında güçlü bir doğru sınıflama olduğunu gösterir. Asıl bilgi ise köşegen dışındadır:

- **Kaçırılan tespitler (alt "background" satırı):** Gerçekte nesne olan birçok örnek "arka plan" olarak tahmin edilmiştir — yaya'da 1.267, motosiklet'te 536, otomobil'de 403, kamyon'da 207. Bu yüksek kaçırma oranı, ölçülen ~0,50 duyarlılık değerinin doğrudan açıklamasıdır.
- **Yanlış pozitifler (sağ "background" sütunu):** Gerçekte arka plan olan bölgelerin nesne sanılması — yaya'da 748, motosiklet'te 319, otomobil'de 239.
- **Trafik ışığı:** Yalnızca 23 doğru tespitle en zayıf sınıftır; bu sonuç, eğitimdeki düşük örnek sayısıyla (978 kutu) tutarlıdır.

### 6.5 Sınıf Bazlı Precision–Recall

![Şekil 3 — Precision-Recall eğrisi](BoxPR_curve.png)

> **Şekil 3.** Sınıf bazlı ve genel precision–recall eğrileri (mAP@0.5).

Şekil 3, performansın sınıflar arasında belirgin biçimde değiştiğini ortaya koyar:

| Sınıf | AP@0.5 |
|---|---:|
| truck | 0,702 |
| motorcycle | 0,668 |
| person | 0,660 |
| car | 0,659 |
| bus | 0,620 |
| bicycle | 0,467 |
| traffic light | 0,313 |
| **Tüm sınıflar** | **0,584** |

En iyi başarım `truck` (0,702), en düşük başarım ise `traffic light` (0,313) sınıfındadır. Az örnekli `bicycle` ve `traffic light` sınıflarının eğrileri belirgin biçimde aşağıda kalmakta; bu da Bölüm 5'te işaret edilen sınıf dengesizliğinin doğrudan sonucudur.

---

## 7. Mesafe Doğrulaması — KITTI Yer-Gerçeği

Mesafe modülü, gerçek 3D mesafe etiketleri ve kalibrasyonla elde edilmiş gerçek kamera odak uzaklığı (707 px) içeren KITTI veri setiyle uçtan uca (tespit + pinhole) doğrulanmıştır.

| Sınıf | Gerçek (GT) | Tahmin | Hata | Tespit IoU |
|---|---:|---:|---:|---:|
| person | 8,41 m | 7,81 m | 0,60 m | 0,87 |
| car | 34,38 m | 31,83 m | 2,55 m | 0,89 |
| car | 58,49 m | 54,12 m | 4,37 m | 0,67 |
| truck | 69,44 m | tespit edilemedi (uzak/küçük) | — | — |

Bulgular:

- **30 m menzil içinde MAE ≈ 0,60 m** ile hedeflenen 3 m'lik eşik rahatça tutturulmuştur. Eşleşen tüm nesneler genelinde MAE ≈ 2,51 m'dir.
- Mesafe arttıkça hata büyümekte (58 m'de 4,37 m), 45 m üzerindeki nesneler ise tamamen kaçırılabilmektedir — bu, pinhole modelinin doğal sınırlamasıdır: nesne küçüldükçe piksel yüksekliği ölçümündeki gürültü orantısız biçimde mesafeye yansır.
- **Kritik bulgu:** Bu doğruluk düzeyi, ancak kameraya özgü **doğru odak uzaklığı** ile elde edilmektedir. Mesafe modülünün gerçek dünyada güvenilir çalışması için her kameranın kalibre edilmesi zorunludur.

---

## 8. Ego Araç (Kaput) Filtresi

Dashcam görüntüsünde, aracın kendi kaputu büyük ve çok yakın bir "car" olarak algılanıyor ve sürekli sahte bir 5 m uyarısı üretiyordu. Çözüm olarak arayüze **"Alttan yoksay (%)"** adlı bir ROI kaydırıcısı eklendi; bu kaydırıcı, görüntünün alt %N bandına tamamen düşen tespitleri eler. Bir test görüntüsünde %20 değeriyle tespit sayısı 14 → 13'e indi ve sahte uyarı ortadan kalktı. Yöntem basit ancak pratik açıdan etkilidir; öğrenmeye dayalı olmadığından ek hesap maliyeti getirmez.

---

## 9. Sınırlamalar

Sonuçlar dürüstçe değerlendirildiğinde aşağıdaki sınırlamalar öne çıkar:

- **Başarım eşiği:** mAP@0.5 = 0,584, hedeflenen 0,60 değerinin hemen altındadır; duyarlılık 0,50 düzeyinde kaldığından kayda değer bir kaçırma söz konusudur.
- **Sınıf dengesizliği:** `bicycle` ve `traffic light` sınıflarındaki örnek azlığı, bu sınıflarda başarımı düşürmektedir.
- **Pinhole hassasiyeti:** Uzak nesnelerde mesafe hatası hızla büyür. Ayrıca gerçek-yükseklik değerleri ortalamalardır; bisikletli (cyclist) gibi atipik durumlarda hata artar.
- **Kalibrasyon bağımlılığı:** Odak uzaklığı kameraya özgüdür; doğru sonuç için kalibrasyon şarttır.
- **Koşul kapsamı:** Model gündüz ve açık hava ağırlıklı verilerle çalışmış olup gece ve yağmur gibi olumsuz koşullarda doğrulanmamıştır.

---

## 10. Gelecek Çalışma

- Türkiye yollarına özgü, daha çok ve daha dengeli veri toplanarak az örnekli sınıfların güçlendirilmesi.
- Duyarlılığı (recall) artırmaya odaklı eğitim ve veri zenginleştirme (augmentation) stratejileri.
- Mesafe kestiriminin, öğrenmeye dayalı bir derinlik modeli (örn. MiDaS) ile karşılaştırılması.
- Video akışında nesne takibi (tracking) eklenerek tek-kare tespitlerin zamansal olarak kararlı hâle getirilmesi.
- Kenar (edge) cihazlarda gerçek zamanlı çalışabilmesi için küçük model varyantı ve INT8 nicemleme (quantization).

---

## 11. Sonuç

Bu çalışma, tek bir gösterge paneli kamerasından ADAS odaklı nesne tespiti ve monoküler mesafe kestirimini birleştiren, çalışan bir boru hattı ortaya koymuştur. İki turlu transfer öğrenme protokolüyle eğitilen YOLO11m modeli mAP@0.5 = 0,584 ve kesinlik 0,760 değerlerine ulaşmış; pinhole tabanlı mesafe modülü ise 30 m menzil içinde MAE ≈ 0,60 m ile hedefin altında kalmıştır. Sınıf dengesizliği, sınırlı duyarlılık ve kalibrasyon bağımlılığı gibi açık sınırlamalara rağmen, sonuçlar GPS'in tek başına veremediği "yakınlık" bağlamının düşük maliyetli, tek kameralı bir yaklaşımla anlamlı doğrulukta elde edilebileceğini göstermektedir.

---

## Kaynaklar

1. Redmon, J., Divvala, S., Girshick, R., & Farhadi, A. (2016). *You Only Look Once: Unified, Real-Time Object Detection.* IEEE Conference on Computer Vision and Pattern Recognition (CVPR).
2. Ultralytics. (2024). *YOLO11.* Ultralytics dokümantasyonu ve açık kaynak deposu.
3. Hartley, R., & Zisserman, A. (2004). *Multiple View Geometry in Computer Vision* (2. baskı). Cambridge University Press.
4. Geiger, A., Lenz, P., & Urtasun, R. (2012). *Are We Ready for Autonomous Driving? The KITTI Vision Benchmark Suite.* IEEE Conference on Computer Vision and Pattern Recognition (CVPR).
5. Lin, T.-Y., Maire, M., Belongie, S., Hays, J., Perona, P., Ramanan, D., Dollár, P., & Zitnick, C. L. (2014). *Microsoft COCO: Common Objects in Context.* European Conference on Computer Vision (ECCV).
6. Roboflow Universe. *ADAS dataset (`woxsen-university-sg474/adas-qcgfg`), sürüm 2.*
7. Voxel51. *FiftyOne — açık kaynak veri kümesi keşif ve değerlendirme aracı.*
8. Streamlit Inc. *Streamlit — Python tabanlı veri uygulaması çerçevesi.*
