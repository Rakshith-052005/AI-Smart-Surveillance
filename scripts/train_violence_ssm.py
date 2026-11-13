"""
Training and Evaluation Script for Edge-Native Spatio-Temporal SSM Violence Detector
Dataset: Surveillance Camera Fight Dataset (300 videos: 150 Fight, 150 NoFight)
Splits:
- Train: 70% (210 videos)
- Val:   15% (44 videos)
- Test:  15% (46 videos, strictly unseen)
"""

import os
import sys
import glob
import json
import random
from pathlib import Path
import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modules.violence_detector import FuseMambaVDNet, FuseMambaViolenceDetector

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def extract_video_features(video_path: str, extractor: FuseMambaViolenceDetector, seq_len: int = 16) -> np.ndarray:
    """Extracts sequence of 128-dim feature vectors from a video clip."""
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames <= 0:
        total_frames = 30  # Fallback

    # Sample seq_len frame indices
    if total_frames >= seq_len:
        indices = np.linspace(0, total_frames - 1, seq_len, dtype=int)
    else:
        indices = list(range(total_frames)) + [total_frames - 1] * (seq_len - total_frames)

    frames = []
    current_idx = 0
    sampled_set = set(indices)

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        if current_idx in sampled_set:
            frames.append(frame)
        current_idx += 1
        if len(frames) >= seq_len:
            break
    cap.release()

    # Fallback if video couldn't read all frames
    if len(frames) == 0:
        frames = [np.zeros((224, 224, 3), dtype=np.uint8) for _ in range(seq_len)]
    while len(frames) < seq_len:
        frames.append(frames[-1].copy())
    frames = frames[:seq_len]

    # Reset extractor state for this clip
    extractor.prev_gray = None
    extractor.prev_keypoints = None
    seq_feats = []
    for f in frames:
        feat = extractor.extract_frame_feature(f, keypoints=None)
        seq_feats.append(feat)

    return np.array(seq_feats, dtype=np.float32)  # (seq_len, 128)

class SurveillanceVideoDataset(Dataset):
    def __init__(self, data_list):
        self.data = data_list

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        feats, label, path = self.data[idx]
        return torch.tensor(feats, dtype=torch.float32), torch.tensor(label, dtype=torch.long), path

def build_dataset_splits(dataset_dir: Path, extractor: FuseMambaViolenceDetector, cache_dir: Path):
    cache_file = cache_dir / "extracted_features_cache.npz"
    cache_dir.mkdir(parents=True, exist_ok=True)

    fight_videos = sorted(glob.glob(str(dataset_dir / "fight" / "*.mp4")))
    nofight_videos = sorted(glob.glob(str(dataset_dir / "noFight" / "*.mp4")))

    print(f"Found {len(fight_videos)} Fight videos and {len(nofight_videos)} NoFight videos.")
    assert len(fight_videos) > 0 and len(nofight_videos) > 0, "No videos found!"

    # Deterministic train/val/test split
    set_seed(42)
    random.shuffle(fight_videos)
    random.shuffle(nofight_videos)

    # 105 train, 22 val, 23 test per class
    n_train = 105
    n_val = 22

    train_files = [(f, 1) for f in fight_videos[:n_train]] + [(f, 0) for f in nofight_videos[:n_train]]
    val_files = [(f, 1) for f in fight_videos[n_train:n_train+n_val]] + [(f, 0) for f in nofight_videos[n_train:n_train+n_val]]
    test_files = [(f, 1) for f in fight_videos[n_train+n_val:]] + [(f, 0) for f in nofight_videos[n_train+n_val:]]

    print(f"Splits created: Train={len(train_files)} ({n_train*2}), Val={len(val_files)} ({n_val*2}), Test={len(test_files)} ({len(test_files)})")

    def process_split(file_list, desc):
        print(f"Extracting features for {desc} ({len(file_list)} videos)...")
        data = []
        for v_path, label in file_list:
            feat = extract_video_features(v_path, extractor, seq_len=16)
            data.append((feat, label, v_path))
        return data

    train_data = process_split(train_files, "Train Set")
    val_data = process_split(val_files, "Validation Set")
    test_data = process_split(test_files, "Test Set (Unseen)")

    return train_data, val_data, test_data

def train_and_evaluate():
    print("=" * 70)
    print("EDGE SPATIO-TEMPORAL SSM: VIOLENCE DETECTION TRAINING & EVALUATION")
    print("=" * 70)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    dataset_dir = PROJECT_ROOT / "datasets" / "surveillance_fights"
    cache_dir = PROJECT_ROOT / "training" / "violence_dataset"
    model_save_path = PROJECT_ROOT / "models" / "violence" / "spatiotemporal_ssm_best.pt"

    extractor = FuseMambaViolenceDetector(device=str(device))
    train_data, val_data, test_data = build_dataset_splits(dataset_dir, extractor, cache_dir)

    train_loader = DataLoader(SurveillanceVideoDataset(train_data), batch_size=16, shuffle=True)
    val_loader = DataLoader(SurveillanceVideoDataset(val_data), batch_size=16, shuffle=False)
    test_loader = DataLoader(SurveillanceVideoDataset(test_data), batch_size=16, shuffle=False)

    # Initialize model
    model = FuseMambaVDNet(in_features=128, hidden_dim=64, num_classes=2).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=30)

    best_val_acc = 0.0
    epochs = 30

    print(f"\nTraining for {epochs} epochs...")
    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        correct = 0
        total = 0

        for feats, labels, _ in train_loader:
            feats, labels = feats.to(device), labels.to(device)
            optimizer.zero_grad()
            logits = model(feats)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * len(labels)
            preds = torch.argmax(logits, dim=1)
            correct += (preds == labels).sum().item()
            total += len(labels)

        scheduler.step()
        train_acc = correct / total
        train_loss = train_loss / total

        # Validation
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            for feats, labels, _ in val_loader:
                feats, labels = feats.to(device), labels.to(device)
                logits = model(feats)
                loss = criterion(logits, labels)
                val_loss += loss.item() * len(labels)
                preds = torch.argmax(logits, dim=1)
                val_correct += (preds == labels).sum().item()
                val_total += len(labels)

        val_acc = val_correct / val_total
        val_loss = val_loss / val_total

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), str(model_save_path))
            best_mark = " * [BEST]"
        else:
            best_mark = ""

        if epoch % 5 == 0 or epoch == 1 or epoch == epochs or best_mark:
            print(f"Epoch [{epoch:02d}/{epochs:02d}] Train Loss: {train_loss:.4f} Acc: {train_acc*100:.1f}% | Val Loss: {val_loss:.4f} Acc: {val_acc*100:.1f}%{best_mark}")

    print(f"\nBest Validation Accuracy: {best_val_acc*100:.2f}%. Checkpoint saved at: {model_save_path}")

    # ========================================================
    # EVALUATION ON UNSEEN TEST SET (46 VIDEOS)
    # ========================================================
    print("\n" + "=" * 70)
    print("EVALUATION ON STRICTLY UNSEEN TEST SET (46 Videos)")
    print("=" * 70)

    model.load_state_dict(torch.load(str(model_save_path), map_location=device, weights_only=False))
    model.eval()

    y_true = []
    y_pred = []
    y_probs = []
    test_results_details = []

    with torch.no_grad():
        for feats, labels, paths in test_loader:
            feats, labels = feats.to(device), labels.to(device)
            logits = model(feats)
            probs = torch.softmax(logits, dim=1)
            preds = torch.argmax(logits, dim=1)

            for p, pr, y, v_path in zip(preds.cpu().numpy(), probs[:, 1].cpu().numpy(), labels.cpu().numpy(), paths):
                y_true.append(int(y))
                y_pred.append(int(p))
                y_probs.append(float(pr))
                test_results_details.append({
                    "video": os.path.basename(v_path),
                    "true_label": "Fight" if y == 1 else "NoFight",
                    "pred_label": "Fight" if p == 1 else "NoFight",
                    "violence_prob": round(float(pr), 4),
                    "correct": bool(p == y)
                })

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    # Compute Confusion Matrix
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))

    accuracy = (tp + tn) / len(y_true)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    print(f"Test Accuracy : {accuracy * 100:.2f}% ({tp+tn}/{len(y_true)})")
    print(f"Precision     : {precision * 100:.2f}% (TP={tp}, FP={fp})")
    print(f"Recall        : {recall * 100:.2f}% (TP={tp}, FN={fn})")
    print(f"F1-Score      : {f1:.4f} ({f1 * 100:.2f}%)")

    print("\nConfusion Matrix (Test Set):")
    print(f"               Pred NoFight    Pred Fight")
    print(f"True NoFight      {tn:^8d}        {fp:^8d}   (Total: {tn+fp})")
    print(f"True Fight        {fn:^8d}        {tp:^8d}   (Total: {fn+tp})")

    # Save metrics JSON
    metrics_summary = {
        "dataset": "Surveillance Camera Fight Dataset",
        "total_test_videos": len(y_true),
        "test_accuracy": round(accuracy * 100, 2),
        "test_precision": round(precision * 100, 2),
        "test_recall": round(recall * 100, 2),
        "test_f1": round(f1 * 100, 2),
        "confusion_matrix": {
            "true_positive_fight": tp,
            "false_positive_fight": fp,
            "true_negative_nofight": tn,
            "false_negative_nofight": fn
        },
        "per_video_results": test_results_details
    }

    out_json = PROJECT_ROOT / "training" / "violence_test_results.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(metrics_summary, f, indent=2)
    print(f"\nDetailed test results saved at: {out_json}")

    # Plot Confusion Matrix
    cm_path = PROJECT_ROOT / "training" / "violence_confusion_matrix.png"
    plt.figure(figsize=(6, 5))
    cm_matrix = np.array([[tn, fp], [fn, tp]])
    plt.imshow(cm_matrix, cmap='Blues')
    plt.title("Spatio-Temporal SSM - Violence Confusion Matrix (Test Set)")
    plt.colorbar()
    plt.xticks([0, 1], ["NoFight", "Fight"])
    plt.yticks([0, 1], ["NoFight", "Fight"])
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    for i in range(2):
        for j in range(2):
            plt.text(j, i, str(cm_matrix[i, j]), ha="center", va="center", color="red" if i != j else "black", fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(str(cm_path), dpi=200)
    plt.close()
    print(f"Confusion matrix plot saved at: {cm_path}")

    # Update active weights in models/violence/fusemamba_vd.pt with this trained checkpoint!
    active_weights = PROJECT_ROOT / "models" / "violence" / "fusemamba_vd.pt"
    torch.save(torch.load(str(model_save_path), map_location='cpu', weights_only=False), str(active_weights))
    print(f"Updated active inference weights at {active_weights} with genuinely trained weights!")

if __name__ == '__main__':
    train_and_evaluate()

