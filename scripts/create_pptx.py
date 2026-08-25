import os
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.enum.shapes import MSO_SHAPE

def set_slide_background(slide):
    background = slide.background
    fill = background.fill
    fill.solid()
    fill.fore_color.rgb = RGBColor(18, 18, 18) # #121212

def add_title(slide, text, top=Inches(0.5)):
    title_box = slide.shapes.add_textbox(Inches(0.5), top, Inches(9), Inches(1))
    tf = title_box.text_frame
    p = tf.paragraphs[0]
    p.text = text
    p.font.size = Pt(36)
    p.font.bold = True
    p.font.color.rgb = RGBColor(255, 255, 255)
    return tf

def add_text(slide, text, left, top, width, height, font_size=20, color=RGBColor(255, 255, 255), bold=False):
    txBox = slide.shapes.add_textbox(left, top, width, height)
    tf = txBox.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = text
    p.font.size = Pt(font_size)
    p.font.color.rgb = color
    p.font.bold = bold
    return tf

def main():
    prs = Presentation()
    prs.slide_width = Inches(16)
    prs.slide_height = Inches(9)
    blank_slide_layout = prs.slide_layouts[6]
    
    # SLIDE 1 - TITLE
    slide1 = prs.slides.add_slide(blank_slide_layout)
    set_slide_background(slide1)
    
    add_text(slide1, "AI-Based Smart Surveillance System", Inches(1), Inches(3.5), Inches(14), Inches(1), 48, bold=True)
    add_text(slide1, "Real-Time Violence and Gun Detection with Automated Alert System", Inches(1), Inches(4.5), Inches(14), Inches(1), 32)
    add_text(slide1, "Mentor Review — Current Progress", Inches(1), Inches(6), Inches(14), Inches(1), 24, RGBColor(255, 255, 255))
    
    # SLIDE 2 - PROBLEM STATEMENT
    slide2 = prs.slides.add_slide(blank_slide_layout)
    set_slide_background(slide2)
    add_title(slide2, "PROBLEM STATEMENT")
    
    content2 = (
        "• Traditional CCTV surveillance depends heavily on human monitoring.\n\n"
        "• Continuous monitoring can lead to delayed response and alert fatigue.\n\n"
        "• Simple weapon detection alone may generate false alarms.\n\n"
        "• Our project aims to combine visual detection with contextual validation."
    )
    add_text(slide2, content2, Inches(1), Inches(2), Inches(14), Inches(6), 28)
    
    # SLIDE 3 - PROJECT OBJECTIVES
    slide3 = prs.slides.add_slide(blank_slide_layout)
    set_slide_background(slide3)
    add_title(slide3, "PROJECT OBJECTIVES")
    
    add_text(slide3, "1. Edge-Native Spatial Weapon Detection", Inches(1), Inches(2.5), Inches(9), Inches(1), 28)
    add_text(slide3, "— COMPLETED", Inches(10), Inches(2.5), Inches(4), Inches(1), 28, RGBColor(0, 255, 0), True)
    
    add_text(slide3, "2. Continuous Spatio-Temporal Violence Detection", Inches(1), Inches(3.5), Inches(9), Inches(1), 28)
    add_text(slide3, "— NEXT PHASE", Inches(10), Inches(3.5), Inches(4), Inches(1), 28, RGBColor(255, 255, 0), True)
    
    add_text(slide3, "3. Environmental Resilience using Zero-DCE", Inches(1), Inches(4.5), Inches(9), Inches(1), 28)
    add_text(slide3, "— NEXT PHASE", Inches(10), Inches(4.5), Inches(4), Inches(1), 28, RGBColor(255, 255, 0), True)
    
    add_text(slide3, "4. Contextual Threat Validation using Pose-Gating", Inches(1), Inches(5.5), Inches(9), Inches(1), 28)
    add_text(slide3, "— COMPLETED", Inches(10), Inches(5.5), Inches(4), Inches(1), 28, RGBColor(0, 255, 0), True)
    
    # SLIDE 4 - OBJECTIVE 1: WEAPON DETECTION
    slide4 = prs.slides.add_slide(blank_slide_layout)
    set_slide_background(slide4)
    add_title(slide4, "Objective 1 — Real-Time Weapon Detection")
    
    content4 = (
        "Project Specifications:\n"
        "• Dataset: YouTube-GDD (5,000 images, 7,153 gun instances)\n"
        "• Model: YOLOv10-N\n"
        "• Hardware: GTX 1650 4GB\n"
        "• Training: 50-epoch training completed\n"
        "• Best trained model saved locally"
    )
    add_text(slide4, content4, Inches(1), Inches(2), Inches(8), Inches(4), 24)
    
    # Flow diagram using text
    add_text(slide4, "YouTube-GDD Dataset\n↓\nYOLOv10-N Training\n↓\nTrained Weapon Detector\n↓\nReal-Time Detection", Inches(9.5), Inches(2.5), Inches(5), Inches(4), 28, bold=True)
    
    # SLIDE 5 - OBJECTIVE 1: RESULTS
    slide5 = prs.slides.add_slide(blank_slide_layout)
    set_slide_background(slide5)
    add_title(slide5, "Objective 1 — Results (AVAILABLE 2-EPOCH DATASET TEST RESULTS)")
    
    rows, cols = 3, 5
    table_shape = slide5.shapes.add_table(rows, cols, Inches(1), Inches(2), Inches(14), Inches(3))
    table = table_shape.table
    
    headers = ["Class", "Precision", "Recall", "mAP50", "mAP50-95"]
    for i, header in enumerate(headers):
        cell = table.cell(0, i)
        cell.text = header
        cell.text_frame.paragraphs[0].font.color.rgb = RGBColor(255, 255, 255)
        cell.fill.solid()
        cell.fill.fore_color.rgb = RGBColor(50, 50, 50)
        
    data = [
        ["Person", "0.740", "0.817", "0.843", "0.632"],
        ["Gun", "0.593", "0.345", "0.433", "0.241"]
    ]
    
    for row_idx, row_data in enumerate(data):
        for col_idx, value in enumerate(row_data):
            cell = table.cell(row_idx + 1, col_idx)
            cell.text = value
            cell.text_frame.paragraphs[0].font.color.rgb = RGBColor(255, 255, 255)
            
    content5 = (
        "• GPU: NVIDIA GTX 1650 4GB\n"
        "• CUDA successfully detected\n"
        "• Training completed without CUDA out-of-memory failure"
    )
    add_text(slide5, content5, Inches(1), Inches(6), Inches(14), Inches(2), 24)
    
    # SLIDE 6 - OBJECTIVE 4: POSE-GATED THREAT VALIDATION
    slide6 = prs.slides.add_slide(blank_slide_layout)
    set_slide_background(slide6)
    add_title(slide6, "Objective 4 — Contextual Threat Validation using Pose-Gated Weapon Detection")
    
    flow6 = (
        "Camera Frame\n"
        "↓\n"
        "YOLOv10 Weapon Detection  +  YOLOv8 Pose Estimation\n"
        "↓\n"
        "Find Wrist Keypoints\n"
        "↓\n"
        "Calculate Wrist–Weapon Distance\n"
        "↓\n"
        "Threshold / Context Check\n"
        "↓\n"
        "Threat / Low-Level Anomaly"
    )
    
    add_text(slide6, flow6, Inches(1), Inches(2), Inches(8), Inches(6), 22, bold=True)
    
    formula_text = (
        "Distance Formula:\n"
        "d = √((xw − xh)² + (yw − yh)²)\n\n"
        "Where:\n"
        "xw, yw = weapon center\n"
        "xh, yh = wrist position"
    )
    
    add_text(slide6, formula_text, Inches(9), Inches(3.5), Inches(6), Inches(4), 28, RGBColor(255, 100, 100))
    
    # SLIDE 7 - CURRENT SYSTEM STATUS
    slide7 = prs.slides.add_slide(blank_slide_layout)
    set_slide_background(slide7)
    add_title(slide7, "CURRENT SYSTEM STATUS")
    
    status_data = [
        ["Dataset preparation", "COMPLETED", RGBColor(0, 255, 0)],
        ["YOLOv10 weapon detection", "COMPLETED", RGBColor(0, 255, 0)],
        ["50-epoch training", "COMPLETED", RGBColor(0, 255, 0)],
        ["Pose-gated validation", "COMPLETED", RGBColor(0, 255, 0)],
        ["Webcam testing", "COMPLETED", RGBColor(0, 255, 0)],
        ["Violence detection / FuseMamba-VD", "NEXT", RGBColor(255, 255, 0)],
        ["Zero-DCE low-light enhancement", "NEXT", RGBColor(255, 255, 0)],
        ["Alert/dashboard integration", "NEXT", RGBColor(255, 255, 0)]
    ]
    
    table_shape7 = slide7.shapes.add_table(len(status_data), 2, Inches(1), Inches(1.5), Inches(10), Inches(5.5))
    table7 = table_shape7.table
    
    for i, (task, status, color) in enumerate(status_data):
        c1 = table7.cell(i, 0)
        c1.text = task
        c1.text_frame.paragraphs[0].font.color.rgb = RGBColor(255, 255, 255)
        c1.text_frame.paragraphs[0].font.size = Pt(20)
        
        c2 = table7.cell(i, 1)
        c2.text = status
        c2.text_frame.paragraphs[0].font.color.rgb = color
        c2.text_frame.paragraphs[0].font.bold = True
        c2.text_frame.paragraphs[0].font.size = Pt(20)
        
    content7 = (
        "• Webcam test: 100 frames completed\n"
        "• Approx. 15–25 FPS observed\n"
        "• CUDA/GPU confirmed"
    )
    add_text(slide7, content7, Inches(11.5), Inches(3), Inches(4), Inches(4), 24)
    
    # SLIDE 8 - WHAT IS NEW / NEXT STEPS
    slide8 = prs.slides.add_slide(blank_slide_layout)
    set_slide_background(slide8)
    add_title(slide8, "WHAT IS DIFFERENT? / NEXT STEPS")
    
    diff_text = (
        "WHAT IS DIFFERENT?\n"
        "• Moving beyond simple weapon bounding-box detection.\n"
        "• Pose information is combined with weapon detection.\n"
        "• Evaluates the spatial relationship between a person and a weapon.\n"
        "• Contextual threat validation instead of treating every detection as a threat."
    )
    add_text(slide8, diff_text, Inches(1), Inches(2), Inches(14), Inches(3), 24, RGBColor(200, 200, 255))
    
    next_text = (
        "NEXT STEPS\n"
        "1. Integrate violence detection.\n"
        "2. Integrate Zero-DCE low-light enhancement.\n"
        "3. Combine all modules into one real-time pipeline.\n"
        "4. Add automated alert/dashboard workflow.\n"
        "5. Perform final performance evaluation."
    )
    add_text(slide8, next_text, Inches(1), Inches(5.5), Inches(14), Inches(3), 24, RGBColor(255, 255, 0))
    
    # Save Presentation
    output_dir = r"P:\AI-Smart-Surveillance\docs\Mentor_Review"
    os.makedirs(output_dir, exist_ok=True)
    
    output_path = os.path.join(output_dir, "AI_Smart_Surveillance_Mentor_Review.pptx")
    prs.save(output_path)
    print(f"Presentation saved successfully to: {output_path}")

if __name__ == "__main__":
    main()
