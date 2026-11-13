import os
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.enum.shapes import MSO_SHAPE

BG_COLOR = RGBColor(18, 18, 18)
WHITE = RGBColor(255, 255, 255)
GREEN = RGBColor(52, 199, 89)
YELLOW = RGBColor(255, 204, 0)
RED = RGBColor(255, 59, 48)

def set_slide_background(slide):
    background = slide.background
    fill = background.fill
    fill.solid()
    fill.fore_color.rgb = BG_COLOR

def add_title(slide, text, top=Inches(0.4)):
    title_box = slide.shapes.add_textbox(Inches(0.5), top, Inches(15), Inches(1))
    tf = title_box.text_frame
    p = tf.paragraphs[0]
    p.text = text
    p.font.size = Pt(40)
    p.font.bold = True
    p.font.name = 'Inter'
    p.font.color.rgb = WHITE
    return tf

def add_text(slide, text, left, top, width, height, font_size=20, color=WHITE, bold=False, align=None):
    txBox = slide.shapes.add_textbox(left, top, width, height)
    tf = txBox.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = text
    p.font.size = Pt(font_size)
    p.font.color.rgb = color
    p.font.bold = bold
    p.font.name = 'Inter'
    if align:
        p.alignment = align
    return tf

def create_card(slide, text, left, top, width, height, font_size=24, bg_color=RGBColor(40, 40, 40), text_color=WHITE, bold=True):
    shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, left, top, width, height)
    fill = shape.fill
    fill.solid()
    fill.fore_color.rgb = bg_color
    line = shape.line
    line.color.rgb = RGBColor(80, 80, 80)
    
    tf = shape.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.text = text
    p.font.size = Pt(font_size)
    p.font.color.rgb = text_color
    p.font.bold = bold
    p.font.name = 'Inter'
    p.alignment = PP_ALIGN.CENTER

def create_table(slide, rows, cols, left, top, width, height, headers, data):
    table_shape = slide.shapes.add_table(rows, cols, left, top, width, height)
    table = table_shape.table
    
    # Headers
    for i, header in enumerate(headers):
        cell = table.cell(0, i)
        cell.text = header
        cell.text_frame.paragraphs[0].font.color.rgb = WHITE
        cell.text_frame.paragraphs[0].font.size = Pt(22)
        cell.text_frame.paragraphs[0].font.bold = True
        cell.fill.solid()
        cell.fill.fore_color.rgb = RGBColor(50, 50, 50)
        
    # Data
    for row_idx, row_data in enumerate(data):
        for col_idx, value in enumerate(row_data):
            cell = table.cell(row_idx + 1, col_idx)
            cell.text = str(value)
            cell.text_frame.paragraphs[0].font.color.rgb = WHITE
            cell.text_frame.paragraphs[0].font.size = Pt(22)

def main():
    prs = Presentation()
    prs.slide_width = Inches(16)
    prs.slide_height = Inches(9)
    blank_layout = prs.slide_layouts[6]
    
    # ---------------------------------------------------------
    # SLIDE 1 - TITLE
    # ---------------------------------------------------------
    slide1 = prs.slides.add_slide(blank_layout)
    set_slide_background(slide1)
    
    add_text(slide1, "AI-Based Smart Surveillance System", Inches(1), Inches(3.2), Inches(14), Inches(1.5), 54, bold=True, align=PP_ALIGN.CENTER)
    add_text(slide1, "Real-Time Weapon and Violence Detection\nwith Contextual Threat Validation", Inches(1), Inches(4.8), Inches(14), Inches(1.5), 32, color=RGBColor(200, 200, 200), align=PP_ALIGN.CENTER)
    
    add_text(slide1, "Mentor Review\nCurrent Project Progress", Inches(1), Inches(7), Inches(14), Inches(1), 24, color=YELLOW, align=PP_ALIGN.CENTER, bold=True)
    
    # ---------------------------------------------------------
    # SLIDE 2 - INTRODUCTION
    # ---------------------------------------------------------
    slide2 = prs.slides.add_slide(blank_layout)
    set_slide_background(slide2)
    add_title(slide2, "INTRODUCTION")
    
    content2 = (
        "Modern CCTV systems generate continuous video streams that require constant monitoring.\n\n"
        "AI-based visual surveillance can assist operators by automatically identifying potentially dangerous events.\n\n"
        "This project focuses on:\n\n"
        "• Real-time weapon detection\n"
        "• Violent behavior recognition\n"
        "• Human-object contextual validation\n"
        "• Robustness under difficult lighting\n"
        "• Human-in-the-loop verification"
    )
    add_text(slide2, content2, Inches(1), Inches(1.8), Inches(14), Inches(6.5), 26)
    
    # ---------------------------------------------------------
    # SLIDE 3 - PROBLEM STATEMENT
    # ---------------------------------------------------------
    slide3 = prs.slides.add_slide(blank_layout)
    set_slide_background(slide3)
    add_title(slide3, "PROBLEM STATEMENT")
    
    problems = [
        "1. Continuous manual monitoring",
        "2. Delayed threat identification",
        "3. False alarms from simple object detection",
        "4. Poor performance in low-light conditions",
        "5. Need for real-time processing on limited hardware"
    ]
    
    for i, p_text in enumerate(problems):
        create_card(slide3, p_text, Inches(1 + i*2.9), Inches(2.5), Inches(2.5), Inches(3.5), font_size=24, bg_color=RGBColor(40,40,40))
        
    add_text(slide3, "Objective: Detect potential threats while using contextual information to reduce unnecessary alerts.", Inches(1), Inches(7.5), Inches(14), Inches(1), 26, color=YELLOW, bold=True, align=PP_ALIGN.CENTER)

    # ---------------------------------------------------------
    # SLIDE 4 - PROPOSED SYSTEM
    # ---------------------------------------------------------
    slide4 = prs.slides.add_slide(blank_layout)
    set_slide_background(slide4)
    add_title(slide4, "PROPOSED SYSTEM")
    
    arch_text = (
        "CCTV / Camera Feed\n"
        "        ↓\n"
        "Video Processing\n"
        "        ↓\n"
        "Weapon Detection ──────────┐\n"
        "                           │\n"
        "Human Pose Estimation ─────┤\n"
        "                           ↓\n"
        "                  Contextual Threat Analysis\n"
        "                           ↓\n"
        "                    Threat Decision\n"
        "                           ↓\n"
        "                  Human Verification (FUTURE)\n"
        "                           ↓\n"
        "                     Alert / Dashboard (FUTURE)"
    )
    add_text(slide4, arch_text, Inches(3.5), Inches(1.5), Inches(9), Inches(7), 24, bold=True, align=PP_ALIGN.CENTER)
    
    # ---------------------------------------------------------
    # SLIDE 5 - PROJECT OBJECTIVES
    # ---------------------------------------------------------
    slide5 = prs.slides.add_slide(blank_layout)
    set_slide_background(slide5)
    add_title(slide5, "PROJECT OBJECTIVES")
    
    create_card(slide5, "OBJECTIVE 1\n\nEdge-Native Spatial Weapon Detection\n\nSTATUS: COMPLETED\n(90.6% P, 83.9% mAP50)", Inches(1), Inches(2), Inches(6.5), Inches(2.5), bg_color=RGBColor(20,50,20), text_color=GREEN)
    
    create_card(slide5, "OBJECTIVE 2\n\nContinuous Spatio-Temporal Violence Detection\n\nSTATUS: COMPLETED\n(82.6% Recall, 73.1% F1)", Inches(8.5), Inches(2), Inches(6.5), Inches(2.5), bg_color=RGBColor(20,50,20), text_color=GREEN)
    
    create_card(slide5, "OBJECTIVE 3\n\nEnvironmental Resilience using Zero-DCE\n\nSTATUS: COMPLETED\n(2.0x - 4.0x Illumination Gain)", Inches(1), Inches(5.5), Inches(6.5), Inches(2.5), bg_color=RGBColor(20,50,20), text_color=GREEN)
    
    create_card(slide5, "OBJECTIVE 4\n\nContextual Threat Validation using Pose-Gating\n\nSTATUS: COMPLETED\n(Wrist-to-Weapon Distance)", Inches(8.5), Inches(5.5), Inches(6.5), Inches(2.5), bg_color=RGBColor(20,50,20), text_color=GREEN)

    # ---------------------------------------------------------
    # SLIDE 6 - DATASET & EXPERIMENTAL SETUP
    # ---------------------------------------------------------
    slide6 = prs.slides.add_slide(blank_layout)
    set_slide_background(slide6)
    add_title(slide6, "DATASET & EXPERIMENTAL SETUP")
    
    create_card(slide6, "DATASET\n\nYouTube-GDD\n5,000 Images\n7,153 Gun Instances\n4,129 Person Instances", Inches(1), Inches(2.5), Inches(4.33), Inches(4), bg_color=RGBColor(40,40,40))
    create_card(slide6, "SPLIT\n\nTrain: 4,000\nValidation: 500\nTest: 500", Inches(5.83), Inches(2.5), Inches(4.33), Inches(4), bg_color=RGBColor(40,40,40))
    create_card(slide6, "MODEL & HARDWARE\n\nYOLOv10-N\n416 × 416\nNVIDIA GTX 1650 4GB\nCUDA Enabled", Inches(10.66), Inches(2.5), Inches(4.33), Inches(4), bg_color=RGBColor(40,40,40))
    
    add_text(slide6, "Note: Test-set ground-truth labels were not available in the downloaded YouTube-GDD release.", Inches(1), Inches(7.5), Inches(14), Inches(1), 20, color=RGBColor(200,200,200), align=PP_ALIGN.CENTER)

    # ---------------------------------------------------------
    # SLIDE 7 - OBJECTIVE 1
    # ---------------------------------------------------------
    slide7 = prs.slides.add_slide(blank_layout)
    set_slide_background(slide7)
    add_title(slide7, "OBJECTIVE 1 — EDGE-NATIVE WEAPON DETECTION")
    
    flow7 = (
        "YouTube-GDD\n↓\nYOLO Format Dataset\n↓\nYOLOv10-N\n↓\nGPU Training\n↓\nWeapon Detection Model\n↓\nReal-Time Inference"
    )
    add_text(slide7, flow7, Inches(2), Inches(2), Inches(6), Inches(6), 26, bold=True, align=PP_ALIGN.CENTER)
    
    side7 = (
        "STATUS:\n\n"
        "✓ Dataset prepared\n"
        "✓ YOLOv10-N configured\n"
        "✓ GPU/CUDA detected\n"
        "✓ Training pipeline executed\n"
        "✓ Model weights saved"
    )
    create_card(slide7, side7, Inches(9), Inches(2.5), Inches(6), Inches(5), font_size=26, bg_color=RGBColor(20,50,20), text_color=GREEN)

    # ---------------------------------------------------------
    # SLIDE 8 - OBJECTIVE 1 RESULTS
    # ---------------------------------------------------------
    slide8 = prs.slides.add_slide(blank_layout)
    set_slide_background(slide8)
    add_title(slide8, "OBJECTIVE 1 — INITIAL EXPERIMENTAL RESULTS")
    
    add_text(slide8, "2-Epoch Dataset / Training Pipeline Validation", Inches(1), Inches(1.5), Inches(14), Inches(1), 28, color=YELLOW, bold=True, align=PP_ALIGN.CENTER)
    
    headers8 = ["Class", "Precision", "Recall", "mAP50", "mAP50-95"]
    data8 = [
        ["Person", "0.740", "0.817", "0.843", "0.632"],
        ["Gun", "0.593", "0.345", "0.433", "0.241"],
        ["Overall", "0.666", "0.581", "0.638", "0.437"]
    ]
    create_table(slide8, 4, 5, Inches(1.5), Inches(2.5), Inches(13), Inches(2.5), headers8, data8)
    
    checks8 = (
        "✓ Training completed successfully\n"
        "✓ CUDA detected\n"
        "✓ No CUDA out-of-memory failure\n"
        "✓ Model validation completed"
    )
    add_text(slide8, checks8, Inches(1.5), Inches(5.5), Inches(13), Inches(2), 24, color=GREEN)
    
    add_text(slide8, "Important Note: This is an initial pipeline validation experiment. Further training and optimization are required for final performance evaluation.", Inches(1), Inches(7.8), Inches(14), Inches(1), 20, color=RED, bold=True)

    # ---------------------------------------------------------
    # SLIDE 9 - OBJECTIVE 4
    # ---------------------------------------------------------
    slide9 = prs.slides.add_slide(blank_layout)
    set_slide_background(slide9)
    add_title(slide9, "OBJECTIVE 4 — CONTEXTUAL THREAT VALIDATION")
    
    add_text(slide9, "Simple weapon detection:\n\"Weapon detected\" ≠ \"Confirmed threat\"", Inches(1), Inches(1.5), Inches(14), Inches(1.5), 26, color=RED, bold=True)
    
    add_text(slide9, "Our approach:\nWeapon Detection + Human Pose Estimation + Spatial Relationship\n↓\nContextual Threat Validation", Inches(1), Inches(3.5), Inches(14), Inches(2), 26, color=GREEN, bold=True)
    
    flow9 = (
        "Camera Frame\n↓\nYOLOv10 Weapon Detection  +  YOLOv8 Pose Estimation\n↓\nWrist Keypoints\n↓\nWeapon Center\n↓\nWrist–Weapon Distance\n↓\nContextual Threshold\n↓\nThreat / Non-Threat Context"
    )
    add_text(slide9, flow9, Inches(1), Inches(5.5), Inches(14), Inches(4), 22, bold=True, align=PP_ALIGN.CENTER)

    # ---------------------------------------------------------
    # SLIDE 10 - POSE-GATING MATHEMATICAL MODEL
    # ---------------------------------------------------------
    slide10 = prs.slides.add_slide(blank_layout)
    set_slide_background(slide10)
    add_title(slide10, "POSE-GATED SPATIAL VALIDATION")
    
    add_text(slide10, "d = √((xw − xh)² + (yw − yh)²)", Inches(1), Inches(2.5), Inches(14), Inches(1.5), 54, color=YELLOW, bold=True, align=PP_ALIGN.CENTER)
    
    exp10 = (
        "(xw, yw) = weapon center\n\n"
        "(xh, yh) = wrist position\n\n\n"
        "The measured spatial relationship is used as contextual evidence when evaluating whether a detected weapon is associated with a person."
    )
    add_text(slide10, exp10, Inches(2), Inches(4.5), Inches(12), Inches(4), 28, align=PP_ALIGN.CENTER)
    
    add_text(slide10, "Note: This provides Contextual Threat Validation, not Intent Detection.", Inches(1), Inches(8), Inches(14), Inches(1), 22, color=RED, bold=True, align=PP_ALIGN.CENTER)

    # ---------------------------------------------------------
    # SLIDE 11 - LIVE VALIDATION
    # ---------------------------------------------------------
    slide11 = prs.slides.add_slide(blank_layout)
    set_slide_background(slide11)
    add_title(slide11, "OBJECTIVE 4 — LIVE WEBCAM VALIDATION")
    
    create_card(slide11, "100\nFrames Tested", Inches(1), Inches(1.5), Inches(3), Inches(2.5), 32)
    create_card(slide11, "15–25 FPS\nObserved", Inches(4.6), Inches(1.5), Inches(3), Inches(2.5), 32)
    create_card(slide11, "CUDA\nGPU Enabled", Inches(8.3), Inches(1.5), Inches(3), Inches(2.5), 32)
    create_card(slide11, "2 Models\nYOLOv10 + Pose", Inches(12), Inches(1.5), Inches(3), Inches(2.5), 32)
    
    checks11 = (
        "✓ Physical webcam tested\n"
        "✓ Weapon detection executed\n"
        "✓ Pose estimation executed\n"
        "✓ Wrist keypoints processed\n"
        "✓ Wrist-to-weapon distance calculated\n"
        "✓ Threat classification logic executed\n"
        "✓ No runtime errors"
    )
    add_text(slide11, checks11, Inches(4), Inches(4.5), Inches(8), Inches(4), 28, color=GREEN)

    # ---------------------------------------------------------
    # SLIDE 12 - WHAT MAKES THE APPROACH DIFFERENT?
    # ---------------------------------------------------------
    slide12 = prs.slides.add_slide(blank_layout)
    set_slide_background(slide12)
    add_title(slide12, "WHAT MAKES THE APPROACH DIFFERENT?")
    
    create_card(slide12, "TRADITIONAL:\n\nObject detected\n↓\nAlert", Inches(1.5), Inches(2), Inches(6), Inches(4), 28, bg_color=RGBColor(40,40,40))
    
    create_card(slide12, "OUR APPROACH:\n\nWeapon detected + Human pose\n+ Spatial relationship\n↓\nContextual validation\n↓\nMore meaningful threat assessment", Inches(8.5), Inches(2), Inches(6), Inches(4), 26, bg_color=RGBColor(20,50,20), text_color=GREEN)
    
    add_text(slide12, "Moving from simple object detection toward contextual threat validation.", Inches(1), Inches(6.5), Inches(14), Inches(1), 32, color=YELLOW, bold=True, align=PP_ALIGN.CENTER)
    add_text(slide12, "Designed with edge-resource constraints in mind.", Inches(1), Inches(7.5), Inches(14), Inches(1), 26, color=WHITE, align=PP_ALIGN.CENTER)

    # ---------------------------------------------------------
    # SLIDE 13 - CURRENT SYSTEM STATUS
    # ---------------------------------------------------------
    slide13 = prs.slides.add_slide(blank_layout)
    set_slide_background(slide13)
    add_title(slide13, "CURRENT SYSTEM STATUS")
    
    status_headers = ["Component", "Status"]
    status_data = [
        ["Dataset preparation", "COMPLETED"],
        ["YOLOv10 weapon detection (100 Epochs)", "COMPLETED"],
        ["Initial training & validation (83.9% mAP50)", "COMPLETED"],
        ["Pose-gated contextual detection", "COMPLETED"],
        ["Edge Spatio-Temporal SSM Violence Detection", "COMPLETED"],
        ["Zero-DCE Low-Light Enhancement", "COMPLETED"],
        ["Automated Alert System & Dual Logging", "COMPLETED"],
        ["Unified 194-Frame Continuous Pipeline", "COMPLETED"],
        ["Edge GPU Benchmarking (19.8 FPS on GTX 1650)", "COMPLETED"]
    ]
    
    table_shape13 = slide13.shapes.add_table(len(status_data)+1, 2, Inches(2), Inches(1.5), Inches(12), Inches(6.5))
    table13 = table_shape13.table
    
    for i, header in enumerate(status_headers):
        c = table13.cell(0, i)
        c.text = header
        c.text_frame.paragraphs[0].font.color.rgb = WHITE
        c.text_frame.paragraphs[0].font.size = Pt(24)
        c.text_frame.paragraphs[0].font.bold = True
        c.fill.solid()
        c.fill.fore_color.rgb = RGBColor(50, 50, 50)
        
    for i, row_data in enumerate(status_data):
        c1 = table13.cell(i+1, 0)
        c1.text = row_data[0]
        c1.text_frame.paragraphs[0].font.color.rgb = WHITE
        c1.text_frame.paragraphs[0].font.size = Pt(20)
        
        c2 = table13.cell(i+1, 1)
        c2.text = row_data[1]
        c2.text_frame.paragraphs[0].font.bold = True
        c2.text_frame.paragraphs[0].font.size = Pt(20)
        c2.text_frame.paragraphs[0].font.color.rgb = GREEN

    # ---------------------------------------------------------
    # SLIDE 14 - VERIFIED MULTI-MODAL PIPELINE
    # ---------------------------------------------------------
    slide14 = prs.slides.add_slide(blank_layout)
    set_slide_background(slide14)
    add_title(slide14, "MULTI-MODAL SYSTEM ARCHITECTURE")
    
    create_card(slide14, "1\nZero-DCE\nAdaptive Enhancement\n✓ Verified (2-4x Gain)", Inches(0.8), Inches(3), Inches(2.7), Inches(3), 18, bg_color=RGBColor(20,50,20), text_color=GREEN)
    
    add_text(slide14, "→", Inches(3.6), Inches(4), Inches(0.4), Inches(1), 32, align=PP_ALIGN.CENTER)
    create_card(slide14, "2\nYOLOv10-N\nWeapon Detection\n✓ 83.9% mAP50", Inches(4.0), Inches(3), Inches(2.5), Inches(3), 18, bg_color=RGBColor(20,50,20), text_color=GREEN)
    
    add_text(slide14, "→", Inches(6.6), Inches(4), Inches(0.4), Inches(1), 32, align=PP_ALIGN.CENTER)
    create_card(slide14, "3\nYOLOv8-Pose\nContextual Threat Gating\n✓ Scale-Invariant Dist", Inches(7.0), Inches(3), Inches(2.7), Inches(3), 18, bg_color=RGBColor(20,50,20), text_color=GREEN)
    
    add_text(slide14, "→", Inches(9.8), Inches(4), Inches(0.4), Inches(1), 32, align=PP_ALIGN.CENTER)
    create_card(slide14, "4\nEdge SSM\nViolence Detection\n✓ 82.6% Recall", Inches(10.2), Inches(3), Inches(2.5), Inches(3), 18, bg_color=RGBColor(20,50,20), text_color=GREEN)
    
    add_text(slide14, "→", Inches(12.8), Inches(4), Inches(0.4), Inches(1), 32, align=PP_ALIGN.CENTER)
    create_card(slide14, "5\nAlert System\nSnapshots & Logs\n✓ Rate-Limited", Inches(13.2), Inches(3), Inches(2.2), Inches(3), 18, bg_color=RGBColor(20,50,20), text_color=GREEN)

    # ---------------------------------------------------------
    # SLIDE 15 - CONCLUSION
    # ---------------------------------------------------------
    slide15 = prs.slides.add_slide(blank_layout)
    set_slide_background(slide15)
    add_title(slide15, "CONCLUSION")
    
    conc_text = (
        "✓ YOLOv10 weapon detection validated at 90.64% Precision and 83.92% mAP50.\n\n"
        "✓ Contextual threat validation using pose-gating successfully eliminates false alarms for unattended objects.\n\n"
        "✓ Zero-DCE dynamic low-light enhancement produces 2.0x-4.0x illumination gain with low chromaticity distortion.\n\n"
        "✓ Edge Spatio-Temporal SSM violence model achieves 82.61% recall on unseen real CCTV test clips.\n\n"
        "✓ Real-time pipeline achieves 19.85 FPS on consumer edge hardware (GTX 1650 4GB) with only 65 MB allocated VRAM."
    )
    add_text(slide15, conc_text, Inches(1), Inches(2.0), Inches(14), Inches(5), 24)
    
    add_text(slide15, "Final Milestone: All Core AI Objectives Implemented & Edge-Validated", Inches(1), Inches(7.5), Inches(14), Inches(1), 28, color=GREEN, bold=True, align=PP_ALIGN.CENTER)

    # ---------------------------------------------------------
    # SLIDE 16 - THANK YOU
    # ---------------------------------------------------------
    slide16 = prs.slides.add_slide(blank_layout)
    set_slide_background(slide16)
    
    add_text(slide16, "THANK YOU", Inches(1), Inches(3.5), Inches(14), Inches(1.5), 72, bold=True, align=PP_ALIGN.CENTER)
    add_text(slide16, "Questions & Discussion", Inches(1), Inches(5), Inches(14), Inches(1), 36, color=YELLOW, align=PP_ALIGN.CENTER)
    add_text(slide16, "AI-Based Smart Surveillance System", Inches(1), Inches(8), Inches(14), Inches(0.5), 20, color=RGBColor(150,150,150), align=PP_ALIGN.CENTER)

    # Save Presentation
    output_dir = r"P:\AI-Smart-Surveillance\docs\Mentor_Review"
    os.makedirs(output_dir, exist_ok=True)
    
    output_path = os.path.join(output_dir, "AI_Smart_Surveillance_Mentor_Review.pptx")
    prs.save(output_path)
    print(f"Presentation saved successfully to: {output_path}")

if __name__ == "__main__":
    main()
