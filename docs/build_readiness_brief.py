"""Build the 5-minute readiness brief with speaker notes."""

from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt

OUT = Path(__file__).with_name("Yalavarthi_Readiness_Brief.pptx")
DESKTOP = Path("/Users/hima/Desktop/Yalavarthi_Readiness_Brief.pptx")

INK = RGBColor(0x1C, 0x19, 0x15)
MUTED = RGBColor(0x5C, 0x56, 0x4C)
BLUE = RGBColor(0x00, 0x21, 0xA5)
ORANGE = RGBColor(0xFA, 0x46, 0x16)
PAPER = RGBColor(0xF7, 0xF4, 0xEF)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
CARD = RGBColor(0xFF, 0xFD, 0xF8)

W, H = Inches(13.333), Inches(7.5)


def set_run(run, text, size, bold=False, color=INK, font="Calibri"):
    run.text = text
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = color
    run.font.name = font


def add_text(slide, text, x, y, w, h, size=20, bold=False, color=INK, align=PP_ALIGN.LEFT):
    box = slide.shapes.add_textbox(x, y, w, h)
    frame = box.text_frame
    frame.word_wrap = True
    p = frame.paragraphs[0]
    p.alignment = align
    set_run(p.add_run(), text, size, bold, color)
    return frame


def add_bullets(slide, items, x, y, w, h, size=18, color=INK, spacing=8):
    box = slide.shapes.add_textbox(x, y, w, h)
    frame = box.text_frame
    frame.word_wrap = True
    for i, item in enumerate(items):
        p = frame.paragraphs[0] if i == 0 else frame.add_paragraph()
        p.alignment = PP_ALIGN.LEFT
        p.space_after = Pt(spacing)
        set_run(p.add_run(), item, size, False, color)
    return frame


def background(slide):
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = PAPER
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, Inches(0.12), H)
    bar.fill.solid()
    bar.fill.fore_color.rgb = ORANGE
    bar.line.fill.background()


def footer(slide, label):
    add_text(slide, label, Inches(0.45), Inches(7.05), Inches(10), Inches(0.3), 12, color=MUTED)
    add_text(
        slide,
        "Hima Yalavarthi  ·  Adaptive RAG",
        Inches(8.4),
        Inches(7.05),
        Inches(4.5),
        Inches(0.3),
        12,
        color=MUTED,
        align=PP_ALIGN.RIGHT,
    )


def notes(slide, text):
    slide.notes_slide.notes_text_frame.text = text


def build():
    prs = Presentation()
    prs.slide_width = W
    prs.slide_height = H
    prs.core_properties.title = "Adaptive RAG — 5-minute readiness brief"
    prs.core_properties.author = "Hima Yalavarthi"
    blank = prs.slide_layouts[6]

    # 1. Title
    s = prs.slides.add_slide(blank)
    background(s)
    add_text(s, "5-minute readiness brief", Inches(0.55), Inches(1.55), Inches(12), Inches(0.4), 18, color=ORANGE)
    add_text(s, "Adaptive RAG", Inches(0.55), Inches(2.05), Inches(12), Inches(0.9), 48, True)
    add_text(
        s,
        "What works, what is still open, and the path to tag v1.0-final.",
        Inches(0.55),
        Inches(3.1),
        Inches(11),
        Inches(0.5),
        22,
        color=MUTED,
    )
    add_text(
        s,
        "Hima Yalavarthi  ·  M.S. AI Systems  ·  University of Florida\nIndividual project  ·  Advisor: Ashish Aggarwal  ·  November 18, 2026",
        Inches(0.55),
        Inches(4.3),
        Inches(11),
        Inches(0.8),
        18,
    )
    notes(
        s,
        "About 20 seconds.\n\n"
        "I’m Hima. This is a five-minute readiness brief on Adaptive RAG. "
        "The system works end to end: you ask a question, it retrieves evidence, checks the answer, "
        "and either returns it with a confidence score or abstains. "
        "The v1.0-final tag is not cut yet. I’ll cover status, dates, the pitch, one STAR story, and two asks.",
    )
    footer(s, "1 of 6")

    # 2. Status
    s = prs.slides.add_slide(blank)
    background(s)
    add_text(s, "Project status", Inches(0.5), Inches(0.28), Inches(8), Inches(0.5), 28, True)
    add_text(s, "0:20 – 1:20", Inches(10.2), Inches(0.35), Inches(2.6), Inches(0.35), 14, color=MUTED, align=PP_ALIGN.RIGHT)

    card = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.45), Inches(1.05), Inches(7.9), Inches(5.7))
    card.fill.solid()
    card.fill.fore_color.rgb = CARD
    card.line.color.rgb = RGBColor(0xE4, 0xDD, 0xD2)

    add_text(s, "Works end to end", Inches(0.7), Inches(1.2), Inches(7.4), Inches(0.4), 18, True, BLUE)
    add_bullets(
        s,
        [
            "Ask a question in the local demo.",
            "Retrieve, rerank, Llama 3.2, evidence check, one retry or abstain.",
            "Held-out, 200 questions: confident errors 50% → 36% versus standard RAG. The interval excludes 0.",
            "Calibration fit only on questions 101–300. Held-out error 0.375 → 0.022.",
        ],
        Inches(0.7),
        Inches(1.7),
        Inches(7.4),
        Inches(2.5),
        16,
        spacing=6,
    )
    add_text(s, "Still open, toward tag v1.0-final", Inches(0.7), Inches(4.25), Inches(7.4), Inches(0.4), 18, True, ORANGE)
    add_bullets(
        s,
        [
            "Retry, held-out files, calibrator, and the demo are local and uncommitted.",
            "No v1.0-final tag yet. The features are done. The tag is one commit away.",
            "Report, video, and reflection are not written. I am not changing the model to chase a win.",
        ],
        Inches(0.7),
        Inches(4.7),
        Inches(7.4),
        Inches(1.8),
        16,
        spacing=6,
    )

    side = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(8.55), Inches(1.05), Inches(4.3), Inches(5.7))
    side.fill.solid()
    side.fill.fore_color.rgb = BLUE
    side.line.fill.background()
    add_text(s, "Kept on purpose", Inches(8.8), Inches(1.3), Inches(3.9), Inches(0.4), 18, True, WHITE)
    add_bullets(
        s,
        [
            "One retry does not beat verified RAG.",
            "A high score can still be a wrong answer.",
            "Some questions abstain even when a sentence contains the answer.",
            "Those three stay in the report.",
        ],
        Inches(8.8),
        Inches(1.9),
        Inches(3.8),
        Inches(4.2),
        16,
        WHITE,
        spacing=10,
    )
    footer(s, "2 of 6")
    notes(
        s,
        "About 60 seconds.\n\n"
        "What works: the full path is live on my laptop. A question goes through MiniLM retrieval, "
        "a cross-encoder rerank, Llama 3.2, an NLI evidence check, and at most one retry. "
        "If support is still weak, it says insufficient evidence. Confidence is computed for that question. "
        "On the held-out 200 questions, adaptive RAG cut confident errors versus standard RAG from 50 percent to 36 percent. "
        "The confidence interval excludes zero. It did not beat verified RAG. "
        "Calibration was fit only on questions 101 to 300. Held-out calibration error fell from 0.375 to 0.022.\n\n"
        "What is still open is release hygiene, not a missing feature. "
        "The retry, the held-out files, the calibrator, and the web demo are on this machine and not yet committed. "
        "There is no v1.0-final tag. The report, video, and reflection are not written. "
        "I am not reopening the model to chase a win. The three limits on the right stay in the report.",
    )

    # 3. Dates
    s = prs.slides.add_slide(blank)
    background(s)
    add_text(s, "Final deliverables plan", Inches(0.5), Inches(0.28), Inches(9), Inches(0.5), 28, True)
    add_text(s, "1:20 – 2:10", Inches(10.2), Inches(0.35), Inches(2.6), Inches(0.35), 14, color=MUTED, align=PP_ALIGN.RIGHT)

    rows = [
        ("Portfolio URL", "Ready Fri Nov 27. URL frozen Mon Nov 30.", "github.com/Hima-yalavarthi"),
        ("GitHub repository", "Commit and tag v1.0-final by Tue Nov 24. Final check Sun Dec 7.", "Due Wed Dec 9"),
        ("Final report", "Outline Mon Nov 24. Draft Wed Dec 2. Locked Sun Dec 7.", "Due Wed Dec 9"),
        ("Presentation video", "Script Wed Dec 3. Record Fri Dec 5. Upload Mon Dec 8.", "Due Wed Dec 9"),
        ("Final reflection", "Draft Sun Dec 6. Submit with the others.", "Due Wed Dec 9"),
    ]
    top = 1.15
    for i, (name, plan, due) in enumerate(rows):
        y = Inches(top + i * 1.1)
        card = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.45), y, Inches(12.4), Inches(0.98))
        card.fill.solid()
        card.fill.fore_color.rgb = CARD
        card.line.color.rgb = RGBColor(0xE4, 0xDD, 0xD2)
        add_text(s, name, Inches(0.7), y + Inches(0.12), Inches(4.2), Inches(0.35), 18, True, BLUE)
        add_text(s, due, Inches(8.6), y + Inches(0.12), Inches(3.9), Inches(0.35), 16, True, ORANGE, align=PP_ALIGN.RIGHT)
        add_text(s, plan, Inches(0.7), y + Inches(0.48), Inches(11.8), Inches(0.4), 16, color=INK)
    footer(s, "3 of 6")
    notes(
        s,
        "About 50 seconds.\n\n"
        "The portfolio URL freezes Monday, November 30. The URL is github.com/Hima-yalavarthi. "
        "I will have this project linked and the README current by Friday, November 27, and I will not change that URL after the 30th.\n\n"
        "The four course files are due Wednesday, December 9. "
        "Final report: outline November 24, full draft December 2, locked December 7. "
        "GitHub repository: one commit and the tag v1.0-final by November 24, then a final check December 7. "
        "Presentation video: script December 3, record December 5, upload December 8. "
        "Final reflection: draft December 6, and submit it with the others on December 9.",
    )

    # 4. Pitch
    s = prs.slides.add_slide(blank)
    background(s)
    add_text(s, "Interview readiness", Inches(0.5), Inches(0.28), Inches(8), Inches(0.45), 28, True)
    add_text(s, "2:10 – 4:10", Inches(10.2), Inches(0.35), Inches(2.6), Inches(0.35), 14, color=MUTED, align=PP_ALIGN.RIGHT)
    add_text(s, "Two target roles", Inches(0.5), Inches(0.95), Inches(6), Inches(0.35), 16, True, BLUE)
    add_text(
        s,
        "1.  Software Engineer, Applied AI\n2.  LLM / RAG Engineer",
        Inches(0.5),
        Inches(1.35),
        Inches(12),
        Inches(0.8),
        22,
        True,
    )
    add_text(s, "Portfolio pitch, about 2 minutes. Full script is in the notes.", Inches(0.5), Inches(2.3), Inches(12), Inches(0.35), 16, color=MUTED)
    points = [
        ("Amazon", "SDE intern, Foundational Security Services. Production Go for TPM-backed keys, fallback paths, and tests."),
        ("Florida", "Agentic Python and FastAPI services: retrieval, evaluation, and tests for hallucination and latency."),
        ("This project", "Held-out confident errors 50% → 36%. One retry does not beat verified RAG. I am keeping that result."),
        ("The number", "A 0.79 score was not 79% correct. Calibration error on held-out answers fell from 0.375 to 0.022."),
    ]
    for i, (title, body) in enumerate(points):
        x = Inches(0.45 + (i % 2) * 6.4)
        y = Inches(2.85 + (i // 2) * 1.9)
        card = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, x, y, Inches(6.15), Inches(1.7))
        card.fill.solid()
        card.fill.fore_color.rgb = CARD
        card.line.color.rgb = RGBColor(0xE4, 0xDD, 0xD2)
        add_text(s, title, x + Inches(0.25), y + Inches(0.15), Inches(5.7), Inches(0.35), 18, True, ORANGE)
        add_text(s, body, x + Inches(0.25), y + Inches(0.55), Inches(5.7), Inches(0.95), 16)
    footer(s, "4 of 6")
    notes(
        s,
        "About 2 minutes. Read this excerpt. Do not read the cards.\n\n"
        "My two target roles are Software Engineer, Applied AI, and LLM or RAG Engineer.\n\n"
        "I build applied AI systems that say when they do not know. "
        "At Amazon I was a software development engineer intern on Foundational Security Services. "
        "I built production Go components for TPM-backed key generation, persistence, and signing, "
        "including fallback paths and tests so a security-critical path could ship. "
        "At the University of Florida I built agentic services in Python and FastAPI: retrieval, evaluation, "
        "and tests for hallucination and latency.\n\n"
        "My capstone is Adaptive RAG. Standard retrieval was confidently wrong on half of a held-out set. "
        "I added an evidence check and one retrieval retry, and I froze every decision on a tuning slice "
        "before I touched the held-out questions. Confident errors fell from 50 percent to 36 percent against standard RAG. "
        "The retry did not beat the verified system, and I am keeping that result. "
        "I also found the confidence score was not a probability. The average score was 0.79 while only 25 percent of answers were exact. "
        "I fit a calibrator on the tuning questions only. On held-out answers, calibration error fell from 0.375 to 0.022. "
        "The demo lets you ask a question and see a score that changes with that question, plus how often that score was actually right.\n\n"
        "I want a role where the model is part of a product, and where evaluation decides what ships.",
    )

    # 5. STAR
    s = prs.slides.add_slide(blank)
    background(s)
    add_text(s, "One STAR story", Inches(0.5), Inches(0.28), Inches(8), Inches(0.45), 28, True)
    add_text(s, "4:10 – 4:50", Inches(10.2), Inches(0.35), Inches(2.6), Inches(0.35), 14, color=MUTED, align=PP_ALIGN.RIGHT)
    add_text(
        s,
        "I would not ship a confidence score I could not explain.",
        Inches(0.5),
        Inches(0.9),
        Inches(12),
        Inches(0.45),
        20,
        True,
        BLUE,
    )
    blocks = [
        ("S", "The adaptive run looked sure of itself: average score 0.79, exact match 25%. Cutoffs from 0.20 to 0.60 changed nothing."),
        ("T", "Decide whether to loosen the check so more answers came back, or to report a number that matched how often answers were right."),
        ("A", "I kept the accept rule. I fit the map only on questions 101–300 and scored 301–500 once. When retry lost to verified RAG, I wrote that down."),
        ("R", "Held-out calibration error 0.375 → 0.022. Mean probability 0.42, against a raw exact-match rate of 0.41."),
    ]
    for i, (letter, body) in enumerate(blocks):
        y = Inches(1.5 + i * 1.3)
        badge = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.5), y, Inches(0.7), Inches(1.05))
        badge.fill.solid()
        badge.fill.fore_color.rgb = ORANGE if letter in ("A", "R") else BLUE
        badge.line.fill.background()
        add_text(s, letter, Inches(0.5), y + Inches(0.28), Inches(0.7), Inches(0.5), 28, True, WHITE, align=PP_ALIGN.CENTER)
        add_text(s, body, Inches(1.45), y + Inches(0.22), Inches(11.2), Inches(0.75), 18)
    footer(s, "5 of 6")
    notes(
        s,
        "About 40 seconds. This is the behavioral story.\n\n"
        "Situation. On the first adaptive run the system looked confident. Average score 0.79. Exact match 25 percent. "
        "A cutoff sweep from 0.20 to 0.60 changed nothing, because abstention followed the evidence check, not the number.\n\n"
        "Task. I had to decide whether to loosen the check so more answers came back, or to report a number that matched how often answers were actually right.\n\n"
        "Action. I kept the accept rule. I fit an isotonic map only on questions 101 to 300, labeled by exact match, and I scored questions 301 to 500 once. "
        "I did not retune after seeing the held-out result. When retry was slightly worse than verified RAG, I wrote that down instead of adding another retry.\n\n"
        "Result. Held-out calibration error went from 0.375 to 0.022. The mean reported probability, 0.42, matches the raw exact-match rate, 0.41. "
        "The point I want an interviewer to hear is that I will not ship a score I cannot explain.",
    )

    # 6. Risks
    s = prs.slides.add_slide(blank)
    background(s)
    add_text(s, "Risks and asks", Inches(0.5), Inches(0.28), Inches(8), Inches(0.45), 28, True)
    add_text(s, "4:50 – 5:00", Inches(10.2), Inches(0.35), Inches(2.6), Inches(0.35), 14, color=MUTED, align=PP_ALIGN.RIGHT)

    left = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.45), Inches(1.15), Inches(6.15), Inches(5.5))
    left.fill.solid()
    left.fill.fore_color.rgb = CARD
    left.line.color.rgb = RGBColor(0xE4, 0xDD, 0xD2)
    add_text(s, "Risk 1", Inches(0.7), Inches(1.35), Inches(5.6), Inches(0.35), 16, True, ORANGE)
    add_text(s, "The URL freezes before the tag exists.", Inches(0.7), Inches(1.8), Inches(5.6), Inches(0.7), 22, True)
    add_text(
        s,
        "Portfolio URL freezes November 30. The finished system is still uncommitted, so the link could point at an old README.",
        Inches(0.7),
        Inches(2.7),
        Inches(5.6),
        Inches(1.3),
        18,
    )
    add_text(s, "Ask", Inches(0.7), Inches(4.2), Inches(5.6), Inches(0.3), 16, True, BLUE)
    add_text(
        s,
        "This week: is “one retry does not beat verified RAG” the claim you want in the final report?",
        Inches(0.7),
        Inches(4.6),
        Inches(5.6),
        Inches(1.5),
        18,
    )

    right = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(6.8), Inches(1.15), Inches(6.05), Inches(5.5))
    right.fill.solid()
    right.fill.fore_color.rgb = CARD
    right.line.color.rgb = RGBColor(0xE4, 0xDD, 0xD2)
    add_text(s, "Risk 2", Inches(7.05), Inches(1.35), Inches(5.5), Inches(0.35), 16, True, ORANGE)
    add_text(s, "A recruiter cannot click a public demo.", Inches(7.05), Inches(1.8), Inches(5.5), Inches(0.8), 22, True)
    add_text(
        s,
        "The demo runs on this laptop with local Ollama. It is not a hosted URL.",
        Inches(7.05),
        Inches(2.8),
        Inches(5.5),
        Inches(1.2),
        18,
    )
    add_text(s, "Ask", Inches(7.05), Inches(4.2), Inches(5.5), Inches(0.3), 16, True, BLUE)
    add_text(
        s,
        "Before November 30: is a two-minute screen recording on the portfolio enough, instead of a hosted demo?",
        Inches(7.05),
        Inches(4.6),
        Inches(5.5),
        Inches(1.5),
        18,
    )
    footer(s, "6 of 6  ·  stop at 5:00")
    notes(
        s,
        "About 30 seconds. Stop at five minutes.\n\n"
        "Two risks. First, the portfolio URL freezes November 30, and the finished system is not committed or tagged. "
        "If I slip past November 24, the link I freeze will point at an old README. "
        "The help I need this week is a yes or no: is the honest result, that one retry does not beat verified RAG, the claim you want in the final report?\n\n"
        "Second, the demo needs a local Ollama server, so a recruiter cannot open a public URL and run it. "
        "The help I need before November 30 is confirmation that a two-minute screen recording on the portfolio is acceptable, instead of a hosted demo.",
    )

    prs.save(OUT)
    prs.save(DESKTOP)
    print(OUT)
    print(DESKTOP)


if __name__ == "__main__":
    build()
