"""Fill the course poster template and drop the instruction slide.

Source numbers are the n=100 HotpotQA development comparison in
docs/validation_audit.md and evaluation/results/*_summary.json.
"""

from __future__ import annotations

import shutil
import zipfile
from io import BytesIO
from pathlib import Path

import qrcode
from lxml import etree
from PIL import Image, ImageDraw, ImageFont
from pptx import Presentation
from pptx.enum.text import MSO_AUTO_SIZE
from pptx.util import Emu, Inches, Pt
from qrcode.constants import ERROR_CORRECT_H

ROOT = Path("/Users/hima/Desktop/adaptive-rag/poster")
ASSETS = ROOT / "assets"
TEMPLATE = Path("/Users/hima/Downloads/Capstone_Poster_Template_FL_Physical_AI_2026.pptx")
OUT_PPTX = ROOT / "Yalavarthi_Poster.pptx"
OUT_PDF = ROOT / "Yalavarthi_Poster.pdf"

BLUE = (0, 33, 165)
ORANGE = (250, 70, 22)
INK = (31, 41, 55)
MUTED = (91, 107, 130)
CARD = (242, 245, 251)
WHITE = (255, 255, 255)
GREEN = (31, 122, 77)
LINE = (154, 165, 184)

FONT = "/System/Library/Fonts/Supplemental/Arial.ttf"
FONT_B = "/System/Library/Fonts/Supplemental/Arial Bold.ttf"

REPO = "https://github.com/Hima-yalavarthi/adaptive-rag"
DEMO = "https://github.com/Hima-yalavarthi/adaptive-rag/blob/main/README.md"
PORTFOLIO = "https://github.com/Hima-yalavarthi"

# Visible poster copy. Counted below; keep the total under 500 words.
TITLE = "Adaptive RAG for Reliable Answers"
AUTHORS = "Hima Yalavarthi\u00b9  \u00b7  Ashish Aggarwal\u00b2"
AFFILIATION = (
    "\u00b9M.S. AI Systems, EGN 6933 / CAI 6826 Capstone, Department of Engineering Education, "
    "University of Florida  \u00b7  \u00b2Project advisor, same department"
)
KEY_RESULT = (
    "Verified RAG cuts confidently wrong answers from 48% to 26% on 100 HotpotQA "
    "questions (95% CI for the drop: \u221222 points [\u221232, \u221213])."
)
PROBLEM = [
    "A laptop QA tool can return a fluent answer the passages do not support.",
    "Standard RAG was confidently wrong on 48 of 100 HotpotQA questions.",
    "Success criteria",
    "At least 10 fewer confident errors per 100 questions.",
    "Under 2 seconds on a laptop.",
]
DATA = [
    "HotpotQA distractor set, CC BY-SA 4.0: 2,000 train and 500 validation questions. The LLM is not fine-tuned.",
    "Results use the first 100 validation questions. No shared IDs with train.",
    "Search stays inside each question\u2019s articles, and the 0.35 cutoff was fit on these same 100.",
]
FIG_CAPTION = "Fig. 1. On-laptop pipeline, from the question to an answer or an abstention."
METHODS = [
    "MiniLM embeddings, an MS MARCO cross-encoder, Llama 3.2 3B in Ollama, and a DeBERTa NLI checker. All local, no API key.",
    "Decision 1. Rerank 20 sentences to 5. Recall at 5 rose from 60% to 72%; the 95% CI excludes zero.",
    "Decision 2. Abstain if the checker rejects the answer or confidence is below 0.35. No fine-tuning. Mean time 1.08 s.",
]
CHART_TITLE = "Confidently wrong rate (lower is better)"
TABLE = [
    ["Metric", "Standard", "Verified", "Target"],
    ["Confident errors", "48%", "26%", "\u2264 38%"],
    ["Recall at 5", "60%", "72%", "beat 60%"],
]
TABLE_CAPTION = "Table 1. n = 100. Errors beat the target. Exact match falls from 40% to 25%."
LATENCY = ["Latency: ", "1.08 s", "Cost: ", "$0 per 1,000 runs"]
PHYSICAL = (
    "Retrieval, reranking, the 3B model, and the evidence check run on the laptop. "
    "The user gets an answer or \u201cinsufficient evidence,\u201d and the question stays on the device."
)
IMPACT = [
    "Limitation: the checker also drops 19 correct answers per 100, and confidence is uncalibrated (mean 0.78 vs. 25% exact match).",
    "Impact: 22 fewer confident wrong answers per 100 questions.",
    "Next: retry retrieval before abstaining, then test the frozen cutoff on questions 301\u2013500.",
]
REFERENCES = (
    "[1] Yang et al., HotpotQA, EMNLP 2018.  "
    "[2] Lewis et al., Retrieval-augmented generation, NeurIPS 2020.  "
    "[3] Reimers and Gurevych, Sentence-BERT, EMNLP 2019.  "
    "[4] Llama 3.2; Ollama; Douze et al., Faiss, 2024."
)
ACK = (
    "Advisor Ashish Aggarwal. Individual project; no partner data or images. "
    "EGN 6933 / CAI 6826, Department of Engineering Education, University of Florida."
)
CONTACT = "yalavarthima@ufl.edu"

PIPELINE = [
    ("1", "Question", BLUE),
    ("2", "MiniLM embed + FAISS, top 20", BLUE),
    ("3", "Cross-encoder rerank, top 5", BLUE),
    ("4", "Llama 3.2 3B, on this laptop", BLUE),
    ("5", "DeBERTa NLI and confidence", BLUE),
    ("6", "Answer, or insufficient evidence", ORANGE),
]


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(FONT_B if bold else FONT, size)


def px(inches: float, dpi: int) -> int:
    return int(round(inches * dpi))


def pt_px(points: float, dpi: int) -> int:
    return max(1, int(round(points * dpi / 72)))


def wrap(text: str, face: ImageFont.FreeTypeFont, max_w: int) -> list[str]:
    lines: list[str] = []
    current = ""
    for word in text.split():
        trial = word if not current else f"{current} {word}"
        if face.getlength(trial) <= max_w:
            current = trial
        else:
            if current:
                lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines


def new_canvas(w_in: float, h_in: float, dpi: int, color=WHITE) -> tuple[Image.Image, ImageDraw.ImageDraw]:
    image = Image.new("RGB", (px(w_in, dpi), px(h_in, dpi)), color)
    return image, ImageDraw.Draw(image)


def qr_image(url: str, size: int) -> Image.Image:
    qr = qrcode.QRCode(error_correction=ERROR_CORRECT_H, box_size=12, border=2)
    qr.add_data(url)
    qr.make(fit=True)
    image = qr.make_image(fill_color="#0021A5", back_color="white").convert("RGB")
    return image.resize((size, size), Image.Resampling.NEAREST)


def draw_pipeline() -> Path:
    dpi = 220
    w_in, h_in = 15.10, 6.90
    image, draw = new_canvas(w_in, h_in, dpi, WHITE)
    width, height = image.size
    n = len(PIPELINE)
    gap = px(0.12, dpi)
    side = px(0.15, dpi)
    box_h = (height - gap * (n - 1) - side * 2) // n
    label = font(pt_px(32, dpi), bold=True)
    num_face = font(pt_px(26, dpi), bold=True)
    for i, (number, text, accent) in enumerate(PIPELINE):
        top = side + i * (box_h + gap)
        draw.rounded_rectangle(
            (side, top, width - side, top + box_h),
            radius=px(0.12, dpi),
            fill=CARD,
        )
        badge = px(0.72, dpi)
        cy = top + box_h // 2
        draw.ellipse((side + px(0.16, dpi), cy - badge // 2, side + px(0.16, dpi) + badge, cy + badge // 2), fill=accent)
        nb = num_face.getbbox(number)
        draw.text(
            (side + px(0.16, dpi) + (badge - (nb[2] - nb[0])) / 2, cy - (nb[3] - nb[1]) / 2 - nb[1]),
            number,
            font=num_face,
            fill=WHITE,
        )
        tb = label.getbbox(text)
        draw.text(
            (side + px(1.10, dpi), cy - (tb[3] - tb[1]) / 2 - tb[1]),
            text,
            font=label,
            fill=INK,
        )
    path = ASSETS / "pipeline.png"
    image.save(path, "PNG")
    return path


def draw_demo() -> Path:
    dpi = 220
    w_in, h_in = 9.40, 6.00
    image, draw = new_canvas(w_in, h_in, dpi, WHITE)
    width, height = image.size
    header_h = px(0.85, dpi)
    draw.rectangle((0, 0, width, header_h), fill=BLUE)
    title_face = font(pt_px(26, dpi), bold=True)
    draw.text((px(0.28, dpi), px(0.24, dpi)), "Recorded HotpotQA run", font=title_face, fill=WHITE)

    y = header_h + px(0.22, dpi)
    q_label = font(pt_px(20, dpi), bold=True)
    q_face = font(pt_px(28, dpi), bold=True)
    draw.text((px(0.28, dpi), y), "QUESTION", font=q_label, fill=ORANGE)
    y += px(0.38, dpi)
    question = "Are the Laleli Mosque and Esma Sultan Mansion located in the same neighborhood?"
    for line in wrap(question, q_face, width - px(0.56, dpi)):
        draw.text((px(0.28, dpi), y), line, font=q_face, fill=INK)
        y += px(0.46, dpi)

    y += px(0.08, dpi)
    rows = [
        ("Llama 3.2 3B answered", "yes", ORANGE),
        ("Gold answer", "no", INK),
        ("System returned", "insufficient evidence", GREEN),
    ]
    row_h = px(0.72, dpi)
    row_face = font(pt_px(24, dpi))
    value_face = font(pt_px(24, dpi), bold=True)
    for label, value, color in rows:
        draw.rounded_rectangle((px(0.22, dpi), y, width - px(0.22, dpi), y + row_h), radius=12, fill=CARD)
        draw.text((px(0.42, dpi), y + px(0.18, dpi)), label, font=row_face, fill=MUTED)
        vb = value_face.getbbox(value)
        draw.text((width - px(0.42, dpi) - (vb[2] - vb[0]), y + px(0.18, dpi)), value, font=value_face, fill=color)
        y += row_h + px(0.10, dpi)

    note = font(pt_px(20, dpi))
    footer = "Gold sentences were retrieved. The wrong answer was stopped."
    for line in wrap(footer, note, width - px(0.56, dpi)):
        draw.text((px(0.28, dpi), y + px(0.06, dpi)), line, font=note, fill=INK)
        y += px(0.34, dpi)
    path = ASSETS / "demo.png"
    image.save(path, "PNG")
    return path


def draw_qr_pair() -> Path:
    dpi = 220
    w_in, h_in = 5.10, 3.60
    image, draw = new_canvas(w_in, h_in, dpi, WHITE)
    width, height = image.size
    label_face = font(pt_px(22, dpi), bold=True)
    items = [("Demo", DEMO), ("Repository", REPO)]
    col_w = width // 2
    qr_size = min(col_w - px(0.35, dpi), height - px(0.70, dpi))
    for i, (label, url) in enumerate(items):
        code = qr_image(url, qr_size)
        x = i * col_w + (col_w - qr_size) // 2
        y = px(0.08, dpi)
        image.paste(code, (x, y))
        bb = label_face.getbbox(label)
        draw.text(
            (i * col_w + (col_w - (bb[2] - bb[0])) / 2, y + qr_size + px(0.04, dpi)),
            label,
            font=label_face,
            fill=INK,
        )
    path = ASSETS / "qr_demo_repo.png"
    image.save(path, "PNG")
    return path


def draw_qr_portfolio() -> Path:
    dpi = 220
    w_in, h_in = 3.00, 2.80
    image, draw = new_canvas(w_in, h_in, dpi, WHITE)
    width, height = image.size
    label_face = font(pt_px(18, dpi), bold=True)
    label = "Portfolio"
    bb = label_face.getbbox(label)
    label_h = bb[3] - bb[1]
    qr_size = min(width - px(0.20, dpi), height - label_h - px(0.28, dpi))
    code = qr_image(PORTFOLIO, qr_size)
    image.paste(code, ((width - qr_size) // 2, px(0.06, dpi)))
    draw.text(
        ((width - (bb[2] - bb[0])) / 2, px(0.08, dpi) + qr_size),
        label,
        font=label_face,
        fill=INK,
    )
    path = ASSETS / "qr_portfolio.png"
    image.save(path, "PNG")
    return path


def crop_logo() -> Path:
    raw = Image.open(ASSETS / "uf_logo.svg.png").convert("RGB")
    # Trim the Quick Look letterbox, then keep a little white margin.
    diff = Image.new("RGB", raw.size, WHITE)
    bbox = ImageChops_difference_bbox(raw, diff)
    if bbox is None:
        cropped = raw
    else:
        pad = 24
        left = max(0, bbox[0] - pad)
        top = max(0, bbox[1] - pad)
        right = min(raw.width, bbox[2] + pad)
        bottom = min(raw.height, bbox[3] + pad)
        cropped = raw.crop((left, top, right, bottom))
    path = ASSETS / "uf_logo.png"
    cropped.save(path, "PNG")
    return path


def ImageChops_difference_bbox(image: Image.Image, blank: Image.Image):
    from PIL import ImageChops

    return ImageChops.difference(image, blank).getbbox()


def set_run(paragraph, text: str, size_pt: float | None = None, bold: bool | None = None) -> None:
    if not paragraph.runs:
        paragraph.add_run()
    paragraph.runs[0].text = text
    for run in paragraph.runs[1:]:
        run.text = ""
    if size_pt is not None:
        paragraph.runs[0].font.size = Pt(size_pt)
    if bold is not None:
        paragraph.runs[0].font.bold = bold


def fill_shape(slide, name: str, lines: list[str], size_pt: float | None = None) -> None:
    shape = next(s for s in slide.shapes if s.name == name)
    frame = shape.text_frame
    frame.word_wrap = True
    frame.auto_size = MSO_AUTO_SIZE.NONE
    paragraphs = list(frame.paragraphs)
    if len(lines) > len(paragraphs):
        raise RuntimeError(f"{name} needs {len(lines)} paragraphs, has {len(paragraphs)}")
    for paragraph, line in zip(paragraphs, lines):
        set_run(paragraph, line, size_pt)
    for paragraph in paragraphs[len(lines) :]:
        set_run(paragraph, "")


def clear_shape(slide, name: str) -> None:
    shape = next(s for s in slide.shapes if s.name == name)
    for paragraph in shape.text_frame.paragraphs:
        set_run(paragraph, "")


def place(slide, image: Path, left, top, width, height) -> None:
    # Keep aspect ratio inside the box. Never stretch.
    with Image.open(image) as im:
        aspect = im.width / im.height
    box_aspect = width / height
    if aspect > box_aspect:
        draw_w = width
        draw_h = int(width / aspect)
        draw_l = left
        draw_t = top + (height - draw_h) // 2
    else:
        draw_h = height
        draw_w = int(height * aspect)
        draw_t = top
        draw_l = left + (width - draw_w) // 2
    slide.shapes.add_picture(str(image), Emu(draw_l), Emu(draw_t), Emu(draw_w), Emu(draw_h))


def delete_slide(prs: Presentation, index: int) -> None:
    slide_id = prs.slides._sldIdLst[index]
    rel_id = slide_id.get("{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id")
    prs.part.drop_rel(rel_id)
    prs.slides._sldIdLst.remove(slide_id)


def build() -> None:
    ASSETS.mkdir(parents=True, exist_ok=True)
    logo = crop_logo()
    pipeline = draw_pipeline()
    demo = draw_demo()
    qrs = draw_qr_pair()
    portfolio = draw_qr_portfolio()

    prs = Presentation(str(TEMPLATE))
    slide = prs.slides[0]

    fill_shape(slide, "Title", [TITLE])
    fill_shape(slide, "Authors", [AUTHORS])
    fill_shape(slide, "Affiliations", [AFFILIATION])

    key = next(s for s in slide.shapes if s.name == "Key result text")
    key.text_frame.word_wrap = True
    key.text_frame.auto_size = MSO_AUTO_SIZE.NONE
    key_p = key.text_frame.paragraphs[0]
    key_p.runs[0].text = "Key result  "
    key_p.runs[1].text = KEY_RESULT

    fill_shape(slide, "Text 13", PROBLEM)
    fill_shape(slide, "Text 18", DATA)
    fill_shape(slide, "Text 25", [FIG_CAPTION], 24)
    fill_shape(slide, "Text 30", METHODS)
    fill_shape(slide, "Text 35", [TABLE_CAPTION], 24)
    fill_shape(slide, "Text 44", LATENCY)
    fill_shape(slide, "Text 49", [PHYSICAL])
    fill_shape(slide, "Text 54", IMPACT)

    refs = next(s for s in slide.shapes if s.name == "References")
    refs.text_frame.word_wrap = True
    refs.text_frame.auto_size = MSO_AUTO_SIZE.NONE
    ref_p = refs.text_frame.paragraphs[0]
    ref_p.runs[0].text = "References  "
    ref_p.runs[0].font.size = Pt(22)
    ref_p.runs[1].text = REFERENCES
    ref_p.runs[1].font.size = Pt(22)

    ack = next(s for s in slide.shapes if s.name == "Acknowledgments")
    ack.text_frame.word_wrap = True
    ack.text_frame.auto_size = MSO_AUTO_SIZE.NONE
    ack.text_frame.paragraphs[0].runs[0].text = "Acknowledgments  "
    ack.text_frame.paragraphs[0].runs[0].font.size = Pt(20)
    ack.text_frame.paragraphs[0].runs[1].text = ACK
    ack.text_frame.paragraphs[0].runs[1].font.size = Pt(20)
    ack.text_frame.paragraphs[1].runs[0].text = "Contact  "
    ack.text_frame.paragraphs[1].runs[0].font.size = Pt(20)
    ack.text_frame.paragraphs[1].runs[1].text = CONTACT
    ack.text_frame.paragraphs[1].runs[1].font.size = Pt(20)

    table_shape = next(s for s in slide.shapes if s.name == "Results table")
    for r, row in enumerate(TABLE):
        for c, value in enumerate(row):
            cell = table_shape.table.cell(r, c)
            set_run(cell.text_frame.paragraphs[0], value, 24)

    chart = next(s for s in slide.shapes if s.has_chart).chart
    title_run = chart.chart_title.text_frame.paragraphs[0].runs[0]
    title_run.text = CHART_TITLE
    title_run.font.size = Pt(24)

    for name in ("Logo placeholder", "Text 24", "Text 41", "Text 43", "Text 58"):
        clear_shape(slide, name)
    for name in ("Shape 23", "Shape 40", "Shape 42", "Shape 57"):
        next(s for s in slide.shapes if s.name == name).line.fill.background()

    logo_box = next(s for s in slide.shapes if s.name == "Logo box")
    # Inset so the wordmark is not stretched and keeps clear space.
    inset_x = int(logo_box.width * 0.06)
    inset_y = int(logo_box.height * 0.28)
    place(
        slide,
        logo,
        logo_box.left + inset_x,
        logo_box.top + inset_y,
        logo_box.width - 2 * inset_x,
        logo_box.height - 2 * inset_y,
    )

    fig_box = next(s for s in slide.shapes if s.name == "Shape 23")
    place(slide, pipeline, fig_box.left, fig_box.top, fig_box.width, fig_box.height)
    demo_box = next(s for s in slide.shapes if s.name == "Shape 40")
    place(slide, demo, demo_box.left, demo_box.top, demo_box.width, demo_box.height)
    qr_box = next(s for s in slide.shapes if s.name == "Shape 42")
    place(slide, qrs, qr_box.left, qr_box.top, qr_box.width, qr_box.height)
    foot = next(s for s in slide.shapes if s.name == "Shape 57")
    place(slide, portfolio, foot.left, foot.top, foot.width, foot.height)

    delete_slide(prs, 1)
    prs.save(str(OUT_PPTX))
    patch_chart(OUT_PPTX)
    print("saved", OUT_PPTX)
    print("words", word_count())
    print("slides", len(Presentation(str(OUT_PPTX)).slides))


def patch_chart(path: Path) -> None:
    ns = {"c": "http://schemas.openxmlformats.org/drawingml/2006/chart"}
    buf = BytesIO(path.read_bytes())
    zin = zipfile.ZipFile(buf, "r")
    files = {name: zin.read(name) for name in zin.namelist()}
    zin.close()

    chart = etree.fromstring(files["ppt/charts/chart1.xml"])
    swaps = {
        "Example": "Confidently wrong",
        "Baseline": "Standard",
        "Your system": "Verified",
        "0.74": "0.48",
        "0.91": "0.26",
        "0.85": "0.38",
    }
    for node in chart.findall(".//c:v", ns):
        if node.text in swaps:
            node.text = swaps[node.text]
    for node in chart.findall(".//c:max", ns):
        if node.get("val") == "1":
            node.set("val", "0.6")
    for node in chart.findall(".//c:numFmt", ns):
        parent = node.getparent().tag.split("}")[-1]
        if parent == "dLbls":
            node.set("formatCode", "0%")
            node.set("sourceLinked", "0")
        elif parent == "valAx":
            node.set("formatCode", "0%")
            node.set("sourceLinked", "0")
    for node in chart.findall(".//{http://schemas.openxmlformats.org/drawingml/2006/main}defRPr"):
        size = int(node.get("sz") or "0")
        if 0 < size < 2200:
            node.set("sz", "2200")
        elif size == 2200:
            node.set("sz", "2400")
    files["ppt/charts/chart1.xml"] = etree.tostring(chart, xml_declaration=True, encoding="UTF-8", standalone=True)

    shared = files["ppt/embeddings/Microsoft_Excel_Worksheet.xlsx"]
    files["ppt/embeddings/Microsoft_Excel_Worksheet.xlsx"] = patch_workbook(shared)

    out = BytesIO()
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as zout:
        for name, data in files.items():
            zout.writestr(name, data)
    path.write_bytes(out.getvalue())


def patch_workbook(blob: bytes) -> bytes:
    src = BytesIO(blob)
    zin = zipfile.ZipFile(src, "r")
    files = {name: zin.read(name) for name in zin.namelist()}
    zin.close()
    strings = files["xl/sharedStrings.xml"].decode("utf-8")
    strings = strings.replace(">Example<", ">Confidently wrong<")
    strings = strings.replace(">Baseline<", ">Standard<")
    strings = strings.replace(">Your system<", ">Verified<")
    files["xl/sharedStrings.xml"] = strings.encode("utf-8")
    sheet = files["xl/worksheets/sheet1.xml"].decode("utf-8")
    sheet = sheet.replace("<v>0.74</v>", "<v>0.48</v>")
    sheet = sheet.replace("<v>0.91</v>", "<v>0.26</v>")
    sheet = sheet.replace("<v>0.85</v>", "<v>0.38</v>")
    files["xl/worksheets/sheet1.xml"] = sheet.encode("utf-8")
    out = BytesIO()
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as zout:
        for name, data in files.items():
            zout.writestr(name, data)
    return out.getvalue()


def word_count() -> int:
    chunks = [
        TITLE,
        AUTHORS,
        AFFILIATION,
        "Key result",
        KEY_RESULT,
        *PROBLEM,
        *DATA,
        FIG_CAPTION,
        *METHODS,
        CHART_TITLE,
        TABLE_CAPTION,
        *LATENCY,
        PHYSICAL,
        *IMPACT,
        "References",
        REFERENCES,
        "Acknowledgments",
        ACK,
        "Contact",
        CONTACT,
        "Inaugural Florida Physical AI Symposium November 19, 2026",
        "Problem & Motivation",
        "Data",
        "System Architecture",
        "Methods",
        "Results",
        "Demo & Deployment",
        "Physical AI Connection",
        "Impact & Next Steps",
        *(text for _, text, _ in PIPELINE),
        "Recorded HotpotQA run QUESTION",
        "Are the Laleli Mosque and Esma Sultan Mansion located in the same neighborhood?",
        "Llama 3.2 3B answered yes Gold answer no System returned insufficient evidence",
        "Gold sentences were retrieved. The wrong answer was stopped.",
        "Demo Repository Portfolio",
    ]
    for row in TABLE:
        chunks.extend(row)
    text = " ".join(chunks)
    return len(text.replace("\u00b9", " ").replace("\u00b2", " ").split())


if __name__ == "__main__":
    build()
