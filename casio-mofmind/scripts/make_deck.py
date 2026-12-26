"""11-slide presentation built from the measured results."""

from __future__ import annotations

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.util import Inches, Pt
from results import kpi_rows, load

from mofmind.core.paths import FIGURES, REPORTS

ACCENT = RGBColor(0x7A, 0x5C, 0x46)


def slide(
    deck: Presentation, title: str, bullets: list[str] = (), image: str | None = None, notes: str = ""
) -> None:
    page = deck.slides.add_slide(deck.slide_layouts[5])
    page.shapes.title.text = title
    page.shapes.title.text_frame.paragraphs[0].font.color.rgb = ACCENT
    page.shapes.title.text_frame.paragraphs[0].font.size = Pt(30)
    if bullets:
        width = Inches(4.6 if image else 9)
        frame = page.shapes.add_textbox(Inches(0.5), Inches(1.6), width, Inches(5.4)).text_frame
        frame.word_wrap = True
        for i, text in enumerate(bullets):
            para = frame.paragraphs[0] if i == 0 else frame.add_paragraph()
            para.text = "• " + text
            para.font.size = Pt(17)
            para.space_after = Pt(9)
    if image:
        page.shapes.add_picture(
            str(FIGURES / f"{image}.png"),
            Inches(5.3 if bullets else 1.5),
            Inches(1.8),
            width=Inches(4.4 if bullets else 7),
        )
    page.notes_slide.notes_text_frame.text = notes


def build() -> None:
    deck = Presentation()
    week, agent, perf = load("week1"), load("agent_eval"), load("perf")
    rows = kpi_rows()
    passed = sum(r[3] == "PASS" for r in rows)
    slide(
        deck,
        "MofMind: a companion that feels alive and stays private",
        [
            "Tiny on-device network: owner recognition, emotion, personality, gestures",
            "Cloud agent turns latent numbers into a diary; a critic enforces privacy and safety",
            f"{passed} of {len(rows)} measured targets pass; the misses are on slide 9",
        ],
        notes="Open with the two promises: feels alive, private and safe.",
    )
    slide(
        deck,
        "Problem",
        [
            "Rule-based toys repeat, do not know who touches them and never grow",
            "A cloud LLM would need audio off-device and is too slow for reactions",
            "Hybrid: react on device in milliseconds, narrate in the cloud from numbers only",
        ],
    )
    slide(
        deck,
        "Data",
        [
            f"CoST: {week['captures']} touch captures",
            f"CREMA-D: {week['clips']} clips, {week['speakers']} speakers",
            f"160 simulated households x 50 days: {week['episodes']:,} episodes",
            f"{week['triplets']:,} triplets",
            f"{week['same_sex_age_share']:.0%} of negatives share sex and age band",
            "Care manuals are synthetic stand-ins",
        ],
        "rulebook_personality_paths",
    )
    slide(
        deck,
        "Model",
        [
            "Branch 1: 128 tone features to a 64-D sphere (triplet + cosine-softmax)",
            "Branch 2: touch x context cross-attention, then GRU over episodes",
            "Heads: valence-arousal, gated personality, 12 gestures",
            "About 0.48 M parameters, exported to ONNX",
        ],
        "entropy_vs_tau",
    )
    slide(
        deck,
        "Recognising the owner without words",
        [
            "Verification on 15 speakers never seen in training",
            "Model selection used validation speakers only",
        ],
        "det_curve",
    )
    slide(
        deck,
        "Emotion and personality",
        [
            "Fast emotion, slow personality with a KL budget",
            "Gate shrinks with age: big changes early, settled by Day 50",
        ],
        "personality_simplex",
    )
    slide(
        deck,
        "MofLife agent and critic",
        [
            "Planner, Executor, Diary writer, Critic; at most 2 rewrites, then a safe template",
            f"{agent['diaries']['diaries']} test-household diaries",
            f"Red team of {agent['redteam']['drafts']} drafts",
            "Offline template writer: LLM quality is not yet measured",
        ],
    )
    slide(
        deck,
        "Privacy by design",
        [
            "No speech-to-text library; CI fails if one is imported",
            "No audio or text columns in the store; schemas forbid extra fields",
            "AES-GCM on the link; guard on bus, API and tools; errors never echo input",
        ],
    )
    fails = [f"{a}: {c} (target {b})" for a, b, c, d in rows if d == "FAIL"]
    slide(deck, "What misses target", fails or ["All measured targets pass"], notes="Be direct about these.")
    slide(
        deck,
        "System performance",
        [
            f"ONNX step P95 {perf['onnx_fp32']['p95_ms']:.2f} ms on a laptop CPU",
            f"BLE publish to receipt P95 {perf['ble']['p95_ms']:.0f} ms with 2% loss",
            f"slots snapshots: {perf['memory']['slots_bytes_per_object']:.0f} bytes per object",
            f"Plain class: {perf['memory']['dict_bytes_per_object']:.0f} bytes per object",
        ],
    )
    slide(
        deck,
        "Limitations and next steps",
        [
            "Behaviour labels come from a rulebook, not from real owners",
            "Tone data is acted English speech, not home audio",
            "Plug in a real LLM and re-run the agent evaluation with an independent red team",
            "Real care manuals, mentor review of 30 diaries, more touch data",
        ],
    )
    deck.save(REPORTS / "MofMind_final_presentation.pptx")
    print("deck saved")


if __name__ == "__main__":
    build()
