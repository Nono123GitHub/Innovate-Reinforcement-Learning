"""
Generate docs/RL_AUTO_Summary.docx — DECODE RL Project Technical Summary.

Usage:
    python tools/generate_summary_doc.py

Requires: python-docx >= 1.0
"""
from __future__ import annotations

import sys
import traceback
from pathlib import Path

try:
    from docx import Document
    from docx.shared import Pt, Cm, RGBColor
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
    from docx.oxml.ns import qn
    from docx.oxml import OxmlElement
except ImportError:
    sys.exit("ERROR: python-docx not installed. Run: pip install python-docx")

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

DARK_BLUE = RGBColor(0x1F, 0x49, 0x7D)   # Word built-in "Dark Blue 2"
LIGHT_GREY = RGBColor(0xF2, 0xF2, 0xF2)  # Table row shading

def _rgb_hex(rgb: RGBColor) -> str:
    """Return 6-char hex string for an RGBColor (which is a tuple subclass)."""
    return f"{rgb[0]:02X}{rgb[1]:02X}{rgb[2]:02X}"


def _set_cell_bg(cell, rgb: RGBColor):
    """Fill a table cell background with an RGB colour."""
    tc = cell._tc
    tcPr = tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), _rgb_hex(rgb))
    tcPr.append(shd)


def _bold_white(cell):
    """Make all text in a header cell bold and white."""
    white = RGBColor(0xFF, 0xFF, 0xFF)
    for para in cell.paragraphs:
        for run in para.runs:
            run.bold = True
            run.font.color.rgb = white
        if not para.runs:
            run = para.add_run("")
            run.bold = True
            run.font.color.rgb = white


def _header_row(table, headers: list[str]):
    """Apply dark-blue header style to the first row."""
    row = table.rows[0]
    for i, h in enumerate(headers):
        cell = row.cells[i]
        cell.text = h
        _set_cell_bg(cell, DARK_BLUE)
        _bold_white(cell)


def _shade_row(row, rgb: RGBColor):
    for cell in row.cells:
        _set_cell_bg(cell, rgb)


def _placeholder(doc, text: str = "[CHART / DATA PENDING]"):
    p = doc.add_paragraph()
    run = p.add_run(text)
    run.italic = True
    run.font.color.rgb = RGBColor(0x99, 0x99, 0x99)  # grey — tuple-indexed internally
    return p


def _add_heading(doc, text: str, level: int = 1):
    doc.add_heading(text, level=level)


def _add_bullet(doc, text: str, indent: int = 0):
    """Add a bullet paragraph using the built-in List Bullet style (safe fallback)."""
    try:
        p = doc.add_paragraph(style="List Bullet")
    except Exception:
        p = doc.add_paragraph()
        p.paragraph_format.left_indent = Cm(indent * 0.75 + 0.75)
    p.add_run(text)
    return p


# ---------------------------------------------------------------------------
# Document sections
# ---------------------------------------------------------------------------

def section_1(doc):
    _add_heading(doc, "1. Project Overview", 1)
    doc.add_paragraph(
        "DECODE is a VEX-style competitive robotics game contested by four autonomous + "
        "teleoperated robots (2v2). This project develops a reinforcement-learning (RL) agent "
        "for the Autonomous (AUTO) phase using Proximal Policy Optimisation (PPO) in a custom "
        "PyBullet-free 2-D physics simulation called Dojo."
    )
    _add_heading(doc, "Game Summary", 2)
    rows = [
        ("Phase", "Duration", "Scoring actions"),
        ("Autonomous", "15 s", "Ball scoring, ramp patterns, start-zone departure"),
        ("Transition", "~3 s", "Overlap buffer"),
        ("Teleoperated", "105 s", "All actions (RL not active)"),
    ]
    t = doc.add_table(rows=len(rows), cols=3)
    t.style = "Table Grid"
    _header_row(t, rows[0])
    for i, r in enumerate(rows[1:], 1):
        for j, v in enumerate(r):
            t.rows[i].cells[j].text = v
        if i % 2 == 0:
            _shade_row(t.rows[i], LIGHT_GREY)

    doc.add_paragraph()
    _add_heading(doc, "Objective", 2)
    doc.add_paragraph(
        "Train a policy that maximises AUTO score (ball scoring + pattern bonuses) while "
        "obeying game rules (G402, G416–G419) and generalising to unseen opponents."
    )


def section_2(doc):
    _add_heading(doc, "2. Simulation Environment (Dojo)", 1)
    _add_heading(doc, "2.1 Physics & State", 2)
    items = [
        "2-D top-down rigid-body sim; 50 Hz control loop, 5 sub-steps",
        "Field: [FIELD_W] × [FIELD_H] cm; four robots (18 cm side), up to 12 artifacts",
        "Robots: continuous (x, y, θ), velocity (v, ω), artifact inventory (0–3 slots)",
        "Ramps: per-alliance 9-slot pattern board; counts matched motif triples",
    ]
    for it in items:
        _add_bullet(doc, it)

    _add_heading(doc, "2.2 Action Space — Box(6,)", 2)
    rows = [
        ("Index", "Name", "Range", "Effect"),
        ("[0]", "move", "[-1, 1]", "Forward / backward velocity"),
        ("[1]", "turn", "[-1, 1]", "Angular velocity"),
        ("[2]", "pickup", "[-1, 1]", "> 0.5 → pick nearest artifact"),
        ("[3]", "launch", "[-1, 1]", "> 0.5 → fire selected ball toward goal"),
        ("[4]", "push_gate", "[-1, 1]", "> 0.5 → push own gate (only in gate zone)"),
        ("[5]", "ball_sel", "[-1, 1]", "< -0.33 → slot 0; [-0.33, 0.33] → slot 1; > 0.33 → slot 2"),
    ]
    t = doc.add_table(rows=len(rows), cols=4)
    t.style = "Table Grid"
    _header_row(t, rows[0])
    for i, r in enumerate(rows[1:], 1):
        for j, v in enumerate(r):
            t.rows[i].cells[j].text = v
        if i % 2 == 0:
            _shade_row(t.rows[i], LIGHT_GREY)

    doc.add_paragraph()
    _add_heading(doc, "2.3 Observation Space — Box(29,)", 2)
    doc.add_paragraph(
        "29-dim flattened vector: robot pose + velocity (6), alliance one-hot (2), "
        "phase/time (2), nearest artifact (4), goal geometry (3), legal-zone flags (2), "
        "ramp fill + pattern matches (2), held ball colors per slot (3), "
        "nearest opponent pose (3), foul counters (2)."
    )
    _placeholder(doc, "[TABLE 2a — Full obs vector index listing — PENDING]")


def section_3(doc):
    _add_heading(doc, "3. Reward Function (V11)", 1)
    doc.add_paragraph(
        "All weights are defined in RewardWeights (reward_shaping.py). "
        "Dense rewards fire every step; sparse rewards fire at discrete events."
    )
    rows = [
        ("Signal", "Type", "Weight", "Rationale"),
        ("shot_scored", "Sparse", "20.0", "Dominant: goal achievement"),
        ("held_gain", "Sparse", "12.0", "Pickup milestone"),
        ("pattern_match_scored", "Sparse", "8.0", "2-pt game value"),
        ("shot_color_match", "Sparse", "8.0", "Correct ball fired for motif slot"),
        ("enter_shot_ready", "Sparse", "6.0", "Aim + legal zone milestone"),
        ("shot_color_miss", "Sparse (−)", "6.0", "Wrong ball fired penalty"),
        ("correct_color_pickup", "Sparse", "4.0", "Deficit-filling pickup bonus"),
        ("enter_launch_legal", "Sparse", "4.0", "First legal-zone entry"),
        ("leave_earned", "Sparse", "2.0", "Start-zone departure"),
        ("aim_quality_step", "Dense", "0.1", "cos(angle_error) in legal zone"),
        ("approach_target", "Dense", "0.08", "Distance closed to target"),
        ("orientation_target", "Dense", "0.05", "Facing target direction"),
        ("carry_step", "Dense (−)", "0.20", "Time-in-carry penalty (anti-camp)"),
        ("stuck_step", "Dense (−)", "0.5", "Immobility penalty"),
        ("spin_step", "Dense (−)", "0.5", "Spin-in-place penalty"),
        ("minor_foul", "Sparse (−)", "3.0", "5-pt game foul"),
        ("major_foul", "Sparse (−)", "9.0", "15-pt game foul (3× minor)"),
        ("auto_contact_foul", "Sparse (−)", "8.0", "G402.A cross-half contact"),
    ]
    t = doc.add_table(rows=len(rows), cols=4)
    t.style = "Table Grid"
    _header_row(t, rows[0])
    for i, r in enumerate(rows[1:], 1):
        for j, v in enumerate(r):
            t.rows[i].cells[j].text = v
        if i % 2 == 0:
            _shade_row(t.rows[i], LIGHT_GREY)

    doc.add_paragraph()
    _placeholder(doc, "[TABLE 3a — Ablation: reward contribution % by episode — PENDING]")


def section_4(doc):
    _add_heading(doc, "4. Action Masking", 1)
    doc.add_paragraph(
        "ActionMaskWrapper (gym.ActionWrapper) hard-blocks physically invalid or strategically "
        "wasteful actions before the environment sees them. Uses direct robot-state reads "
        "(no _get_obs() call) to minimise overhead (~7 % mask latency)."
    )
    _add_heading(doc, "Launch mask — ALL conditions must hold:", 2)
    for cond in [
        "artifacts_held > 0 (has ammo)",
        "in legal launch zone (_launch_is_legal)",
        "dist_to_goal ≤ LAUNCH_RANGE",
        "|angle_error| ≤ LAUNCH_ANGLE_TOLERANCE",
    ]:
        _add_bullet(doc, cond)

    _add_heading(doc, "Push mask:", 2)
    _add_bullet(doc, "Robot must be inside own gate zone rect — prevents G417 fouls")

    doc.add_paragraph()
    doc.add_paragraph(
        "ball_sel (action[5]) is always passed through unmodified; the mask does not "
        "constrain which ball is fired, only whether any launch is permitted."
    )


def section_5(doc):
    _add_heading(doc, "5. Training Pipeline", 1)
    rows_cfg = [
        ("Parameter", "Value"),
        ("Algorithm", "PPO (stable-baselines3)"),
        ("Parallel envs", "8 (SubprocVecEnv)"),
        ("Observation normalisation", "VecNormalize (clip_obs=10)"),
        ("Opponent level (training)", "AILevel.RANDOM (fast_opponents=True)"),
        ("Opponent level (eval)", "AILevel.SMART"),
        ("Episode scope", "AUTO + TRANSITION only (rl_auto_only=True)"),
        ("Total timesteps", "[TBD — e.g. 5 M]"),
        ("Policy network", "MlpPolicy [TBD arch]"),
        ("Learning rate", "[TBD]"),
        ("n_steps", "[TBD]"),
        ("batch_size", "[TBD]"),
        ("γ (gamma)", "[TBD]"),
        ("λ (gae_lambda)", "[TBD]"),
    ]
    t = doc.add_table(rows=len(rows_cfg), cols=2)
    t.style = "Table Grid"
    _header_row(t, rows_cfg[0])
    for i, r in enumerate(rows_cfg[1:], 1):
        t.rows[i].cells[0].text = r[0]
        t.rows[i].cells[1].text = r[1]
        if i % 2 == 0:
            _shade_row(t.rows[i], LIGHT_GREY)

    doc.add_paragraph()
    _placeholder(doc, "[CHART 5a — Training curve: mean episode reward vs. timesteps — PENDING]")
    _placeholder(doc, "[CHART 5b — shot_scored, pattern_match_scored, color_match_acc per epoch — PENDING]")

    _add_heading(doc, "5.1 Performance", 2)
    rows_perf = [
        ("Metric", "Baseline", "Optimised", "Gain"),
        ("Steps / sec (8 envs)", "[TBD]", "[TBD]", "[TBD ×]"),
        ("Mask overhead / step", "~50 %", "~7 %", "~7×"),
        ("fast_opponents speedup", "—", "~1.55×", "AILevel.RANDOM"),
        ("Pattern dedup savings", "2× calls/step", "1× (cached)", "~0 ms"),
    ]
    t2 = doc.add_table(rows=len(rows_perf), cols=4)
    t2.style = "Table Grid"
    _header_row(t2, rows_perf[0])
    for i, r in enumerate(rows_perf[1:], 1):
        for j, v in enumerate(r):
            t2.rows[i].cells[j].text = v
        if i % 2 == 0:
            _shade_row(t2.rows[i], LIGHT_GREY)


def section_6(doc):
    _add_heading(doc, "6. Evaluation", 1)
    doc.add_paragraph(
        "eval_decode.py runs N episodes with a frozen policy against AILevel.SMART opponents "
        "and reports score distributions, foul rates, and pattern metrics."
    )
    rows = [
        ("Metric", "Description", "Target"),
        ("Mean AUTO score (hero)", "Red/Blue total balls scored in AUTO", "[TBD] pts"),
        ("Pattern match rate", "Episodes where ramp pattern increases ≥ 1", "[TBD] %"),
        ("Shot color accuracy", "hero_shot_color_match / (match + miss)", "[TBD] %"),
        ("Foul rate", "Major + minor fouls per episode", "< 0.5 / ep"),
        ("Win rate vs SMART", "Hero alliance wins > opponent", "[TBD] %"),
    ]
    t = doc.add_table(rows=len(rows), cols=3)
    t.style = "Table Grid"
    _header_row(t, rows[0])
    for i, r in enumerate(rows[1:], 1):
        for j, v in enumerate(r):
            t.rows[i].cells[j].text = v
        if i % 2 == 0:
            _shade_row(t.rows[i], LIGHT_GREY)

    doc.add_paragraph()
    _placeholder(doc, "[CHART 6a — Score distribution histogram (RL vs scripted baseline) — PENDING]")
    _placeholder(doc, "[CHART 6b — Color accuracy over training — PENDING]")


def section_7(doc):
    _add_heading(doc, "7. Deployment — ONNX → Android Java", 1)
    doc.add_paragraph(
        "The trained PyTorch policy is exported to ONNX and loaded on-device via "
        "onnxruntime-android. VecNormalize statistics (mean, variance) are baked in as "
        "pre-processing constants before export."
    )

    _add_heading(doc, "7.1 Export Checklist", 2)
    rows_onnx = [
        ("Step", "Tool / File", "Status"),
        ("1. Freeze VecNormalize stats", "vec_env.save() → stats.pkl", "[TODO]"),
        ("2. Wrap policy + normalisation", "onnx_export.py", "[TODO]"),
        ("3. Export to ONNX opset 17", "torch.onnx.export()", "[TODO]"),
        ("4. Validate with onnxruntime (Python)", "tools/validate_onnx.py", "[TODO]"),
        ("5. Bundle .onnx in Android assets", "app/src/main/assets/", "[TODO]"),
        ("6. Java inference wrapper", "RobotPolicy.java", "[TODO]"),
        ("7. On-device integration test", "Emulator + real device", "[TODO]"),
    ]
    t = doc.add_table(rows=len(rows_onnx), cols=3)
    t.style = "Table Grid"
    _header_row(t, rows_onnx[0])
    for i, r in enumerate(rows_onnx[1:], 1):
        for j, v in enumerate(r):
            t.rows[i].cells[j].text = v
        if i % 2 == 0:
            _shade_row(t.rows[i], LIGHT_GREY)

    doc.add_paragraph()
    _add_heading(doc, "7.2 Sim-to-Real Gap — Target Tolerances", 2)
    rows_s2r = [
        ("Parameter", "Sim value", "Real target", "Test method"),
        ("Motor latency", "0 ms", "≤ 20 ms", "Step-response on bench"),
        ("Position jitter (σ)", "0 cm", "≤ 2 cm", "Static encoder log, 30 s"),
        ("Heading jitter (σ)", "0 °", "≤ 3 °", "Gyro log, 30 s"),
        ("Ball pickup radius", "PICKUP_RANGE cm", "[TBD] cm", "Physical drop test, N=50"),
        ("Launch trajectory error", "Deterministic", "≤ [TBD] cm at goal", "10-shot mean"),
        ("Loop rate", "50 Hz (sim)", "≥ 20 Hz (real)", "Timing log on hardware"),
    ]
    t2 = doc.add_table(rows=len(rows_s2r), cols=4)
    t2.style = "Table Grid"
    _header_row(t2, rows_s2r[0])
    for i, r in enumerate(rows_s2r[1:], 1):
        for j, v in enumerate(r):
            t2.rows[i].cells[j].text = v
        if i % 2 == 0:
            _shade_row(t2.rows[i], LIGHT_GREY)

    doc.add_paragraph()
    _placeholder(doc, "[CHART 7a — Jitter test: position / heading noise distribution on real hardware — PENDING]")

    _add_heading(doc, "7.3 Known Sim-to-Real Risks", 2)
    for risk in [
        "Wheel slip: sim assumes ideal traction; carpet friction may differ",
        "Ball dynamics: sim uses point pickups; real intake has mechanical variability",
        "Sensor noise: sim observation is noiseless; real encoders/IMU add drift",
        "Opponent behaviour: real robots will diverge from scripted SMART model",
        "Field asymmetry: physical field tolerances (±1 cm) not modelled in sim",
    ]:
        _add_bullet(doc, risk)


def section_8(doc):
    _add_heading(doc, "8. Versioning & Next Steps", 1)
    _add_heading(doc, "Version history summary", 2)
    rows = [
        ("Version", "Key change"),
        ("V1–V5", "Baseline env, basic pickup/score rewards"),
        ("V6–V8", "Action masking, foul penalties, stuck/spin penalties"),
        ("V9", "Legal-zone milestones, carry-step anti-camp"),
        ("V10", "Pattern matching reward signals, observability"),
        ("V11", "Split foul weights (minor/major), deficit-aware color pickup, "
                "shot_color_match/miss, ball_sel action, fast_opponents, lazy info"),
    ]
    t = doc.add_table(rows=len(rows), cols=2)
    t.style = "Table Grid"
    _header_row(t, rows[0])
    for i, r in enumerate(rows[1:], 1):
        t.rows[i].cells[0].text = r[0]
        t.rows[i].cells[1].text = r[1]
        if i % 2 == 0:
            _shade_row(t.rows[i], LIGHT_GREY)

    doc.add_paragraph()
    _add_heading(doc, "Immediate next steps", 2)
    steps = [
        "Run V11 training run and capture baseline metrics (fill TABLE placeholders)",
        "ONNX export pipeline: freeze VecNormalize → export → validate",
        "Android Java inference wrapper (RobotPolicy.java)",
        "Hardware jitter test: position + heading noise characterisation",
        "Sim-to-real gap closure: add sensor-noise wrapper to training envs",
        "Curriculum: progressive opponent difficulty (RANDOM → SIMPLE → SMART)",
        "Multi-agent training: co-train hero + ally",
    ]
    for s in steps:
        _add_bullet(doc, s)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    doc = Document()

    # --- Title ---
    title = doc.add_heading("DECODE RL — Autonomous Phase: Technical Summary", 0)
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    doc.add_paragraph("Version 11  ·  February 2026  ·  DRAFT").alignment = WD_ALIGN_PARAGRAPH.CENTER
    doc.add_paragraph()

    section_1(doc)
    doc.add_page_break()
    section_2(doc)
    doc.add_page_break()
    section_3(doc)
    doc.add_page_break()
    section_4(doc)
    section_5(doc)
    doc.add_page_break()
    section_6(doc)
    doc.add_page_break()
    section_7(doc)
    doc.add_page_break()
    section_8(doc)

    out = Path(__file__).parent.parent / "docs" / "RL_AUTO_Summary.docx"
    out.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out))
    print(f"Saved: {out}")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.exit(1)
