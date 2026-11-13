from pathlib import Path
from ultralytics import YOLO


def main():

    # ============================================================
    # PROJECT PATHS
    # ============================================================

    PROJECT = Path(r"P:\AI-Smart-Surveillance")

    MODEL_PATH = (
        PROJECT
        / "training"
        / "yolov10n_youtube_gdd_100"
        / "weights"
        / "best.pt"
    )

    DATA_PATH = PROJECT / "configs" / "dataset.yaml"

    print("=" * 70)
    print("AI SMART SURVEILLANCE - YOLOv10 EVALUATION")
    print("=" * 70)

    # ============================================================
    # CHECK FILES
    # ============================================================

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found:\n{MODEL_PATH}"
        )

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset YAML not found:\n{DATA_PATH}"
        )

    print("\nModel:")
    print(MODEL_PATH)

    print("\nDataset:")
    print(DATA_PATH)

    # ============================================================
    # LOAD MODEL
    # ============================================================

    print("\nLoading YOLOv10 model...")

    model = YOLO(str(MODEL_PATH))

    # ============================================================
    # VALIDATION
    # ============================================================

    print("\nRunning validation...")
    print("Please wait...\n")

    results = model.val(
        data=str(DATA_PATH),
        imgsz=416,
        batch=4,
        device=0,
        workers=0,
        plots=True,
        save_json=True,
        verbose=True
    )

    # ============================================================
    # OVERALL RESULTS
    # ============================================================

    precision = results.box.mp
    recall = results.box.mr
    map50 = results.box.map50
    map5095 = results.box.map

    print("\n")
    print("=" * 70)
    print("OVERALL RESULTS")
    print("=" * 70)

    print(f"Precision    : {precision:.3f} ({precision * 100:.1f}%)")
    print(f"Recall       : {recall:.3f} ({recall * 100:.1f}%)")
    print(f"mAP50        : {map50:.3f} ({map50 * 100:.1f}%)")
    print(f"mAP50-95     : {map5095:.3f} ({map5095 * 100:.1f}%)")

    # ============================================================
    # CLASS-WISE RESULTS
    # ============================================================

    print("\n")
    print("=" * 70)
    print("CLASS-WISE RESULTS")
    print("=" * 70)

    for i, class_name in enumerate(model.names):

        p = results.box.p[i]
        r = results.box.r[i]
        ap50 = results.box.ap50[i]
        ap = results.box.ap[i]

        print(f"\nClass: {class_name}")

        print(f"  Precision : {p:.3f} ({p * 100:.1f}%)")
        print(f"  Recall    : {r:.3f} ({r * 100:.1f}%)")
        print(f"  mAP50     : {ap50:.3f} ({ap50 * 100:.1f}%)")
        print(f"  mAP50-95  : {ap:.3f} ({ap * 100:.1f}%)")

    # ============================================================
    # SAVED RESULTS
    # ============================================================

    print("\n")
    print("=" * 70)
    print("RESULT FILES")
    print("=" * 70)

    print("\nResults saved at:")
    print(results.save_dir)

    print("\nGenerated files include:")
    print("  confusion_matrix.png")
    print("  confusion_matrix_normalized.png")
    print("  PR_curve.png")
    print("  P_curve.png")
    print("  R_curve.png")
    print("  F1_curve.png")
    print("  results.png")

    print("\n")
    print("=" * 70)
    print("EVALUATION COMPLETED SUCCESSFULLY")
    print("=" * 70)


# ============================================================
# WINDOWS SAFE START
# ============================================================

if __name__ == "__main__":
    main()