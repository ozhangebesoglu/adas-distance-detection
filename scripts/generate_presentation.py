"""
generate_presentation.py — ADAS projesi sunumu
==============================================
Otomotiv teması: çelik mavisi + amber accent, kalın başlık.
"""

from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN
from pptx.util import Cm, Emu, Pt


# ============================================================
# Otomotiv paleti
# ============================================================
STEEL_DEEP = RGBColor(0x1B, 0x2A, 0x41)      # çok koyu lacivert (kapak)
STEEL = RGBColor(0x2C, 0x3E, 0x50)            # çelik mavisi
STEEL_SOFT = RGBColor(0x4A, 0x5A, 0x70)      # body metni
AMBER = RGBColor(0xF3, 0x9C, 0x12)            # amber accent (yol işareti)
AMBER_SOFT = RGBColor(0xFD, 0xF1, 0xD8)      # çok açık amber (kart arkaplanı)
LINE_GRAY = RGBColor(0xD0, 0xD7, 0xDE)
INK = RGBColor(0x1A, 0x1F, 0x2E)
MUTED = RGBColor(0x90, 0x99, 0xA8)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)


SLIDE_W = Cm(25.4)
SLIDE_H = Cm(19.05)
LEFT_PAD = Cm(2.0)


# ============================================================
# Yardımcılar
# ============================================================
def _set_text(p, text, *, size=18, bold=False, color=INK,
              align=None, italic=False, font_name="Calibri"):
    p.text = text
    if align is not None:
        p.alignment = align
    for run in p.runs:
        run.font.size = Pt(size)
        run.font.bold = bold
        run.font.italic = italic
        run.font.color.rgb = color
        run.font.name = font_name


def _new_slide(prs, bg=WHITE):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = bg
    return slide


def _add_left_block(slide):
    """Sol kenarda kalın çelik mavisi blok (sunum boyu)."""
    block = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE,
        Cm(0), Cm(0),
        Cm(1.0), SLIDE_H,
    )
    block.fill.solid()
    block.fill.fore_color.rgb = STEEL
    block.line.fill.background()
    # Amber alt çizgi (akıllı vurgu)
    accent = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE,
        Cm(0), SLIDE_H - Cm(0.2),
        Cm(1.0), Cm(0.2),
    )
    accent.fill.solid()
    accent.fill.fore_color.rgb = AMBER
    accent.line.fill.background()


def _add_top_bar(slide, eyebrow: str):
    """Üst etiket — küçük amber kategori."""
    if not eyebrow:
        return
    eb = slide.shapes.add_textbox(LEFT_PAD, Cm(1.0), Cm(20), Cm(0.7))
    _set_text(eb.text_frame.paragraphs[0],
              eyebrow.upper(), size=11, bold=True, color=AMBER)


def _add_header(slide, title: str, eyebrow: str = ""):
    _add_left_block(slide)
    _add_top_bar(slide, eyebrow)
    # Başlık (kalın, geniş)
    title_y = Cm(1.8) if eyebrow else Cm(1.3)
    tb = slide.shapes.add_textbox(LEFT_PAD, title_y, Cm(21.5), Cm(2))
    _set_text(tb.text_frame.paragraphs[0], title, size=32, bold=True,
              color=STEEL)
    # İnce amber çizgi
    line = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE,
        LEFT_PAD, Cm(4.2),
        Cm(2.5), Cm(0.08),
    )
    line.fill.solid()
    line.fill.fore_color.rgb = AMBER
    line.line.fill.background()


# ============================================================
# Slayt tipleri
# ============================================================
def add_title_slide(prs):
    """Kapak — koyu lacivert + amber dikey accent + büyük başlık."""
    slide = _new_slide(prs, bg=STEEL_DEEP)

    # Sağdan amber dikey çizgi (yol işaretleme gibi)
    for i in range(3):
        bar = slide.shapes.add_shape(
            MSO_SHAPE.RECTANGLE,
            Cm(22.5 + i * 0.5), Cm(2 + i * 0.8),
            Cm(0.1), Cm(15 - i * 1.5),
        )
        bar.fill.solid()
        bar.fill.fore_color.rgb = AMBER if i == 0 else RGBColor(0x80, 0x55, 0x10)
        bar.line.fill.background()

    # Üst kategori
    cat = slide.shapes.add_textbox(Cm(2.5), Cm(5), Cm(20), Cm(1))
    _set_text(cat.text_frame.paragraphs[0],
              "DİJİTAL GÖRÜNTÜ ÇÖZÜMLEME · 2026",
              size=13, bold=True, color=AMBER)

    # Ana başlık (büyük, beyaz, bold)
    tb = slide.shapes.add_textbox(Cm(2.5), Cm(6.3), Cm(20), Cm(5))
    tf = tb.text_frame
    tf.word_wrap = True
    _set_text(tf.paragraphs[0],
              "Filo Aracı Kamerası için",
              size=32, color=RGBColor(0xC9, 0xD2, 0xE3))
    p2 = tf.add_paragraph()
    _set_text(p2, "Nesne Tespiti ve Mesafe Tahmini",
              size=42, bold=True, color=WHITE)

    # Alt aksent
    bar = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE,
        Cm(2.5), Cm(13),
        Cm(3.5), Cm(0.12),
    )
    bar.fill.solid()
    bar.fill.fore_color.rgb = AMBER
    bar.line.fill.background()

    # Ekip
    team = slide.shapes.add_textbox(Cm(2.5), Cm(13.5), Cm(20), Cm(2))
    tf = team.text_frame
    _set_text(tf.paragraphs[0],
              "Özhan Gebeşoğlu  ·  Seyit Can Göroğlu",
              size=18, color=WHITE)
    p2 = tf.add_paragraph()
    _set_text(p2, "Mersin Üniversitesi Erdemli UTBYO",
              size=12, color=RGBColor(0x90, 0x99, 0xA8))


def add_content_slide(prs, title: str, bullets: list, eyebrow: str = ""):
    slide = _new_slide(prs)
    _add_header(slide, title, eyebrow)
    body = slide.shapes.add_textbox(LEFT_PAD, Cm(4.8), Cm(21.5), Cm(13))
    tf = body.text_frame
    tf.word_wrap = True
    for i, text in enumerate(bullets):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = "›  " + text  # amber chevron tarzı
        p.font.size = Pt(17)
        p.font.color.rgb = STEEL_SOFT
        p.font.name = "Calibri"
        p.space_after = Pt(9)


def add_image_slide(prs, title: str, image_path: Path,
                    caption: str = "", eyebrow: str = ""):
    slide = _new_slide(prs)
    _add_header(slide, title, eyebrow)
    if image_path and image_path.exists():
        # Görüntü çerçeve
        frame = slide.shapes.add_shape(
            MSO_SHAPE.RECTANGLE,
            Cm(5.5), Cm(5.0), Cm(14.4), Cm(11.0),
        )
        frame.fill.solid()
        frame.fill.fore_color.rgb = WHITE
        frame.line.color.rgb = STEEL
        frame.line.width = Emu(9525)  # ~0.75pt
        slide.shapes.add_picture(
            str(image_path),
            left=Cm(5.8), top=Cm(5.3),
            height=Cm(10.4),
        )
    if caption:
        cap = slide.shapes.add_textbox(LEFT_PAD, Cm(16.5), Cm(21.5), Cm(1.2))
        _set_text(cap.text_frame.paragraphs[0], caption,
                  size=12, italic=True, color=MUTED,
                  align=PP_ALIGN.CENTER)


def add_metric_cards_slide(prs, title: str, metrics: list,
                           eyebrow: str = "", footnote: str = ""):
    """Metric kartları — Amber accent."""
    slide = _new_slide(prs)
    _add_header(slide, title, eyebrow)

    n = len(metrics)
    if n == 0:
        return

    total_w_cm = 21.5
    gap_cm = 0.5
    card_w_cm = (total_w_cm - gap_cm * (n - 1)) / n
    card_h_cm = 7.5
    card_top_cm = 6.0

    for i, (value, label, *rest) in enumerate(metrics):
        sublabel = rest[0] if rest else ""
        left_cm = 2.0 + i * (card_w_cm + gap_cm)

        # Kart
        card = slide.shapes.add_shape(
            MSO_SHAPE.RECTANGLE,
            Cm(left_cm), Cm(card_top_cm),
            Cm(card_w_cm), Cm(card_h_cm),
        )
        card.fill.solid()
        card.fill.fore_color.rgb = AMBER_SOFT
        card.line.fill.background()

        # Sol amber dikey kalın çubuk (kart aksenti)
        side_bar = slide.shapes.add_shape(
            MSO_SHAPE.RECTANGLE,
            Cm(left_cm), Cm(card_top_cm),
            Cm(0.18), Cm(card_h_cm),
        )
        side_bar.fill.solid()
        side_bar.fill.fore_color.rgb = AMBER
        side_bar.line.fill.background()

        # Büyük rakam
        val_box = slide.shapes.add_textbox(
            Cm(left_cm), Cm(card_top_cm + 1.0),
            Cm(card_w_cm), Cm(3),
        )
        _set_text(val_box.text_frame.paragraphs[0], value,
                  size=48, bold=True, color=STEEL,
                  align=PP_ALIGN.CENTER)

        # Label
        lab_box = slide.shapes.add_textbox(
            Cm(left_cm), Cm(card_top_cm + 4.3),
            Cm(card_w_cm), Cm(1.0),
        )
        _set_text(lab_box.text_frame.paragraphs[0], label,
                  size=14, bold=True, color=STEEL_SOFT,
                  align=PP_ALIGN.CENTER)

        if sublabel:
            sub_box = slide.shapes.add_textbox(
                Cm(left_cm), Cm(card_top_cm + 5.5),
                Cm(card_w_cm), Cm(1.5),
            )
            _set_text(sub_box.text_frame.paragraphs[0], sublabel,
                      size=11, italic=True, color=MUTED,
                      align=PP_ALIGN.CENTER)

    if footnote:
        fn = slide.shapes.add_textbox(LEFT_PAD, Cm(15.8), Cm(21.5), Cm(2))
        tf = fn.text_frame
        tf.word_wrap = True
        for i, line in enumerate(footnote.split("\n")):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            _set_text(p, line, size=10, italic=True, color=MUTED)


def add_formula_slide(prs, title: str, formula: str, explanation: list,
                      eyebrow: str = ""):
    """Mesafe formülü slaytı — formül büyük, açıklama altta."""
    slide = _new_slide(prs)
    _add_header(slide, title, eyebrow)

    # Formül kutusu
    box = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE,
        Cm(2.0), Cm(5.5),
        Cm(21.5), Cm(3.5),
    )
    box.fill.solid()
    box.fill.fore_color.rgb = STEEL_DEEP
    box.line.fill.background()

    fb = slide.shapes.add_textbox(Cm(2.0), Cm(6.3), Cm(21.5), Cm(2))
    _set_text(fb.text_frame.paragraphs[0], formula,
              size=30, bold=True, color=AMBER,
              align=PP_ALIGN.CENTER, font_name="Cascadia Mono")

    # Açıklama
    body = slide.shapes.add_textbox(LEFT_PAD, Cm(10), Cm(21.5), Cm(8))
    tf = body.text_frame
    tf.word_wrap = True
    for i, t in enumerate(explanation):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = "›  " + t
        p.font.size = Pt(16)
        p.font.color.rgb = STEEL_SOFT
        p.space_after = Pt(8)


def add_closing_slide(prs):
    slide = _new_slide(prs, bg=STEEL_DEEP)
    # Amber dikey çubuk
    bar = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE,
        Cm(2.5), Cm(7),
        Cm(0.25), Cm(5),
    )
    bar.fill.solid()
    bar.fill.fore_color.rgb = AMBER
    bar.line.fill.background()

    tb = slide.shapes.add_textbox(Cm(3.2), Cm(7), Cm(20), Cm(2.5))
    _set_text(tb.text_frame.paragraphs[0], "Teşekkürler",
              size=58, bold=True, color=WHITE)

    qa = slide.shapes.add_textbox(Cm(3.2), Cm(10.5), Cm(20), Cm(1.5))
    _set_text(qa.text_frame.paragraphs[0], "Soru & Cevap",
              size=22, color=AMBER)

    team = slide.shapes.add_textbox(Cm(3.2), Cm(13.0), Cm(20), Cm(2))
    tf = team.text_frame
    _set_text(tf.paragraphs[0],
              "Özhan Gebeşoğlu · Seyit Can Göroğlu",
              size=14, color=RGBColor(0xC9, 0xD2, 0xE3))
    p2 = tf.add_paragraph()
    _set_text(p2, "Mersin Üniversitesi Erdemli UTBYO — 2026",
              size=11, color=MUTED)


# ============================================================
# Ana akış
# ============================================================
def main():
    project_root = Path(__file__).resolve().parent.parent
    out_path = project_root / "docs" / "sunum.pptx"
    out_path.parent.mkdir(exist_ok=True)

    prs = Presentation()
    prs.slide_width = SLIDE_W
    prs.slide_height = SLIDE_H

    # Görsel yolları
    test_jpg = project_root / "Test.jpg"
    val_dir = project_root / "data" / "images" / "val"
    val_imgs = sorted(val_dir.glob("GH*.jpg"))
    val_img = val_imgs[0] if val_imgs else None

    # 1 — Kapak
    add_title_slide(prs)

    # 2 — Ajanda
    add_content_slide(
        prs,
        title="Sunum Akışı",
        eyebrow="Ajanda",
        bullets=[
            "Problem tanımı — ADAS ve filo takip",
            "Motivasyon — GPS neden yetmez",
            "İlgili literatür — YOLO, COCO, pinhole",
            "Sistem mimarisi — YOLO11m + Pinhole",
            "Veri seti hazırlığı",
            "Mesafe tahmini matematiği",
            "Aşamalı geliştirmeler (4 aşama)",
            "Tespit örnekleri — sonuçlar",
            "Sınırlamalar ve gelecek çalışma",
        ],
    )

    # 3 — Problem
    add_content_slide(
        prs,
        title="Problem Tanımı",
        eyebrow="Bölüm 1",
        bullets=[
            "Filo takip sistemleri büyük ölçüde GPS'e dayanır",
            "Aracın çevresinde ne olduğunu GPS söyleyemez",
            "Yaya, araç, trafik ışığı tespiti — kazaların önemli sebepleri",
            "ADAS (Advanced Driver Assistance) çözümü gerekiyor",
            "Stereo / LiDAR pahalı → monoküler kamera tek seçenek",
        ],
    )

    # 4 — Motivasyon
    add_content_slide(
        prs,
        title="Motivasyon",
        eyebrow="Bölüm 1",
        bullets=[
            "Dashcam (sürüş kamerası) gittikçe yaygınlaşıyor",
            "Tek kamera + akıllı algoritma = düşük maliyet",
            "5 metre yakın nesnelere sesli/görsel uyarı",
            "Filo işletme maliyeti: cihaz başına < 1500 TL hedef",
            "Akademik açıdan: YOLO11 + Pinhole + Streamlit pipeline",
        ],
    )

    # 5 — Literatür
    add_content_slide(
        prs,
        title="İlgili Literatür",
        eyebrow="Bölüm 2",
        bullets=[
            "Redmon et al. — YOLO: tek aşamalı (single-shot) detector",
            "YOLO11 / Ultralytics — pretrained COCO ağırlıkları",
            "Hartley & Zisserman — pinhole kamera geometrisi",
            "BDD100K — Berkeley DeepDrive dashcam veri seti",
            "MiDaS / DPT — monoküler depth estimation (alternatif)",
        ],
    )

    # 6 — Sistem mimarisi
    add_content_slide(
        prs,
        title="Sistem Mimarisi",
        eyebrow="Yöntem",
        bullets=[
            "1. Dashcam görüntüsü → ObjectDetector (YOLO11m wrapper)",
            "2. COCO 80 sınıfı → 7 hedef sınıf filtrele (yaya, araç, ışık)",
            "3. Her bbox için adaptif gerçek-yükseklik tahmini",
            "4. Pinhole denkleminden mesafe çöz",
            "5. Belirsizlik hesabı (1-conf) × distance × 0.3",
            "6. 5 m altı için kırmızı uyarı + bbox kalınlaştırma",
        ],
    )

    # 7 — Veri seti
    add_content_slide(
        prs,
        title="Veri Seti Stratejisi",
        eyebrow="Veri",
        bullets=[
            "Hedef sınıflar: person, bicycle, car, motorcycle, bus, truck, traffic light (7 sınıf)",
            "Kaynak 1: COCO-2017 trafik subset (FiftyOne ile çekildi)",
            "Kaynak 2: Roboflow Universe dashcam dataseti (7-sınıfa remap)",
            "1. tur: 2500 train / 500 val (sadece COCO)",
            "Birleşik (2. tur): ~13.000 görüntü — araç sınıfları güçlendirildi",
            "Eğitim ortamı: Google Colab T4 GPU (colab-mcp ile uzaktan)",
        ],
    )

    # 8 — Pinhole formülü
    add_formula_slide(
        prs,
        title="Mesafe Tahmini — Pinhole Modeli",
        eyebrow="Yöntem · Matematik",
        formula="mesafe  =  ( gerçek_yükseklik × focal_length )  /  piksel_yüksekliği",
        explanation=[
            "Pinhole kamera modeli, benzer üçgenler ilkesine dayanır",
            "Gerçek yükseklik bilinir: yaya 1.70m, sedan 1.50m, otobüs 3.20m",
            "Focal length kameraya özgü — kalibrasyon ile geri hesaplanır",
            "Piksel yüksekliği = YOLO11'in bbox y2-y1 değeri",
            "Tek bir bölme — anlaşılabilir ve hızlı",
        ],
    )

    # 9 — Aşamalı geliştirmeler
    add_content_slide(
        prs,
        title="Aşamalı Geliştirmeler",
        eyebrow="Yöntem · Optimizasyon",
        bullets=[
            "Aşama 1: Çözünürlük-duyarlı focal length ölçeklemesi (1920px ref)",
            "Aşama 2: İnteraktif sahne-içi kalibrasyon aracı (Streamlit)",
            "Aşama 3: Bbox aspect-ratio'sundan adaptif yükseklik (sedan/SUV)",
            "Aşama 4: Belirsizlik hesabı — '6.0m ± 1.2m' formatında",
            "Sonuç: 720p ↔ 4K görüntülerde tutarlı mesafe ölçümü",
        ],
    )

    # 10 — Test görüntüsü
    if test_jpg.exists():
        add_image_slide(
            prs,
            title="Tespit Örneği",
            eyebrow="Sonuçlar",
            image_path=test_jpg,
            caption="Dashcam görüntüsünde tespit + mesafe tahmini (YOLO11m, 7 sınıf)",
        )

    # 11 — Metric kartları (sonuçlar)
    add_metric_cards_slide(
        prs,
        title="Sayısal Sonuçlar",
        eyebrow="Sonuçlar · YOLO11m fine-tune (COCO + Roboflow birleşik)",
        metrics=[
            ("0.584", "mAP@0.5", "epoch 17 / 20"),
            ("0.76", "Precision", "Recall: 0.50"),
            ("6.7x", "İyileşme", "eski 0.087'ye karşı"),
        ],
        footnote="• YOLO11m (20M parametre) — birleşik ~13k görüntü, T4 GPU\n"
                 "• 7 sınıf: person, bicycle, car, motorcycle, bus, truck, traffic light\n"
                 "• 2 turlu eğitim: COCO (0.555) → COCO+Roboflow (0.584), precision 0.62→0.76",
    )

    # 12 — Sınırlamalar
    add_content_slide(
        prs,
        title="Sınırlamalar",
        eyebrow="Akademik dürüstlük",
        bullets=[
            "mAP@0.5 = 0.584 — hedefin (0.60) hemen altında, ek/dengeli veriyle artar",
            "Adaptif yükseklik bbox aspect-ratio'sundan tahmin (heuristik)",
            "Gece / yağmur / pus koşullarında tespit doğruluğu düşer",
            "Çok uzak nesnelerde (50m+) pinhole hassasiyeti azalır",
            "Kamera kalibrasyonu cihaz başına yapılmalı (chessboard ile)",
        ],
    )

    # 13 — Gelecek çalışma
    add_content_slide(
        prs,
        title="Gelecek Çalışma",
        eyebrow="Yol haritası",
        bullets=[
            "BDD100K subset (1000+ görüntü) ile yeniden fine-tuning",
            "MiDaS / DPT depth estimation karşılaştırması — PSNR/MAE",
            "Video desteği — mp4 dosyası akış işleme",
            "Ardışık framelerde mesafe değişiminden göreli hız tahmini",
            "Mobil entegrasyon — Android NDK + TFLite (YOLO11 INT8)",
        ],
    )

    # 14 — Teşekkür
    add_closing_slide(prs)

    prs.save(out_path)
    print(f"✅ Sunum oluşturuldu: {out_path}")
    print(f"   Slayt: {len(prs.slides)} · Tema: Otomotiv (çelik mavi + amber)")


if __name__ == "__main__":
    main()
