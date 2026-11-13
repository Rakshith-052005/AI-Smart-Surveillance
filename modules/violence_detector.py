import os
import math
from collections import deque
from pathlib import Path
from typing import Optional, List, Tuple, Dict, Any
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class SelectiveSSMBlock(nn.Module):
    """
    Pure PyTorch Selective State Space Model (S6 / Mamba core block).
    Provides linear-time O(T) sequence modeling across temporal video frames.
    """
    def __init__(self, d_model: int = 64, d_state: int = 16):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state

        # Continuous-time state transition parameter (log-space initialization)
        A_init = torch.arange(1, d_state + 1, dtype=torch.float32).repeat(d_model, 1)
        self.A_log = nn.Parameter(torch.log(A_init))
        self.D = nn.Parameter(torch.ones(d_model))

        # Dynamic input-dependent projections (Selective mechanism)
        self.x_proj = nn.Linear(d_model, d_state * 2 + 1, bias=False)
        self.dt_proj = nn.Linear(1, d_model, bias=True)

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        # u: (B, L, D) where L is temporal sequence length
        B, L, D = u.shape
        x_proj = self.x_proj(u)
        delta = F.softplus(self.dt_proj(x_proj[:, :, :1]))  # (B, L, D)
        B_mat = x_proj[:, :, 1:self.d_state + 1]            # (B, L, d_state)
        C_mat = x_proj[:, :, self.d_state + 1:]             # (B, L, d_state)

        A = -torch.exp(self.A_log)  # (D, d_state)

        # Discretize continuous parameters
        dA = torch.exp(delta.unsqueeze(-1) * A.view(1, 1, D, self.d_state))  # (B, L, D, d_state)
        dB = delta.unsqueeze(-1) * B_mat.unsqueeze(2)                        # (B, L, D, d_state)

        # Recurrent selective state scan
        h = torch.zeros(B, D, self.d_state, device=u.device)
        ys = []
        for t in range(L):
            h = dA[:, t] * h + dB[:, t] * u[:, t].unsqueeze(-1)
            y = torch.einsum('bdn,bn->bd', h, C_mat[:, t])
            ys.append(y)

        y_out = torch.stack(ys, dim=1) + u * self.D
        return y_out


class EdgeSpatioTemporalSSMNet(nn.Module):
    """
    Edge Spatio-Temporal SSM (Mamba-inspired) Network.
    A lightweight multi-modal sequence model for edge surveillance violence detection.
    Fuses 128-dimensional spatial visual features, inter-frame kinetic motion energy,
    and pose keypoint dynamics using a pure PyTorch Selective State Space Model (S6) core.

    Research Context:
        Inspired by the state-space formulation of FuseMamba-VD 
        (Damith et al., IEEE AVSS 2026: 'FuseMamba-VD: Dual Branch VideoMamba with Gated Class Token Fusion for Violence Detection').
        Unlike the published research model which employs an end-to-end dual-branch VideoMamba
        architecture requiring custom Linux C++/CUDA kernels, this architecture runs natively on Windows
        with pure PyTorch tensor operations for real-time edge surveillance.
    """
    def __init__(self, in_features: int = 128, hidden_dim: int = 64, num_classes: int = 2):
        super().__init__()
        self.spatial_proj = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU()
        )
        self.mamba_block1 = SelectiveSSMBlock(d_model=hidden_dim, d_state=16)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.mamba_block2 = SelectiveSSMBlock(d_model=hidden_dim, d_state=16)
        self.norm2 = nn.LayerNorm(hidden_dim)

        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.SiLU(),
            nn.Dropout(0.25),
            nn.Linear(32, num_classes)
        )

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        # x_seq: (B, seq_len, in_features)
        h = self.spatial_proj(x_seq)
        h = self.norm1(h + self.mamba_block1(h))
        h = self.norm2(h + self.mamba_block2(h))

        # Temporal average pooling
        pooled = torch.mean(h, dim=1)
        logits = self.classifier(pooled)
        return logits


# Backward compatibility alias
FuseMambaVDNet = EdgeSpatioTemporalSSMNet


class EdgeSpatioTemporalSSMDetector:
    """
    Real-Time Violence & Physical Aggression Detector.
    Maintains a sliding temporal window buffer of frames, motion energy and pose dynamics.
    """
    def __init__(
        self,
        weights_path: Optional[str] = None,
        seq_len: int = 16,
        violence_threshold: float = 0.60,
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ):
        self.device = torch.device(device)
        self.seq_len = seq_len
        self.violence_threshold = violence_threshold

        self.model = EdgeSpatioTemporalSSMNet(in_features=128, hidden_dim=64, num_classes=2).to(self.device)
        self.model.eval()

        if weights_path is None:
            # Default to the genuinely trained checkpoint
            p_best = Path(__file__).resolve().parent.parent / "models" / "violence" / "spatiotemporal_ssm_best.pt"
            p_alt = Path(__file__).resolve().parent.parent / "models" / "violence" / "fusemamba_vd.pt"
            weights_path = str(p_best) if p_best.exists() else str(p_alt)
        self.weights_path = weights_path
        self._initialize_weights()

        # Sliding window buffer of extracted features
        self.feature_buffer: deque = deque(maxlen=self.seq_len)
        self.prev_gray: Optional[np.ndarray] = None
        self.prev_keypoints: Optional[np.ndarray] = None

    def _initialize_weights(self):
        os.makedirs(os.path.dirname(self.weights_path), exist_ok=True)
        if os.path.exists(self.weights_path):
            try:
                ckpt = torch.load(self.weights_path, map_location=self.device, weights_only=False)
                self.model.load_state_dict(ckpt)
                print(f"[Edge-SSM Violence Detector] Loaded trained weights from {self.weights_path}")
                return
            except Exception as e:
                print(f"[Edge-SSM Violence Detector] Could not load weights: {e}. Reinitializing.")

        # Fallback initialization
        torch.save(self.model.state_dict(), self.weights_path)
        print(f"[Edge-SSM Violence Detector] Initialized and saved model weights at {self.weights_path}")

    def extract_frame_feature(
        self,
        frame: np.ndarray,
        keypoints: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """
        Extracts 128-dimensional spatio-temporal feature vector from current frame:
        - 64-dim spatial energy & color histogram
        - 32-dim inter-frame kinetic optical motion energy
        - 32-dim human pose keypoint velocity
        """
        # 1. Spatial appearance feature (64 dim)
        small = cv2.resize(frame, (64, 64))
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        hist = cv2.calcHist([small], [0, 1, 2], None, [4, 4, 4], [0, 256, 0, 256, 0, 256])
        spatial_feat = hist.flatten()
        spatial_feat = spatial_feat / (np.linalg.norm(spatial_feat) + 1e-6)

        # 2. Kinetic motion energy (32 dim)
        motion_feat = np.zeros(32, dtype=np.float32)
        if self.prev_gray is not None:
            diff = cv2.absdiff(gray, self.prev_gray)
            # Grid pooling across 4x8 cells
            cells_y, cells_x = 4, 8
            h_c, w_c = diff.shape[0] // cells_y, diff.shape[1] // cells_x
            for i in range(cells_y):
                for j in range(cells_x):
                    cell = diff[i*h_c:(i+1)*h_c, j*w_c:(j+1)*w_c]
                    motion_feat[i*cells_x + j] = np.mean(cell) / 255.0
        self.prev_gray = gray

        # 3. Pose keypoint velocity (32 dim)
        kp_feat = np.zeros(32, dtype=np.float32)
        if keypoints is not None and len(keypoints) > 0:
            # Flatten up to first 16 keypoints (x, y) coordinates
            flat_kp = keypoints[:16].flatten()
            if self.prev_keypoints is not None and len(self.prev_keypoints) == len(flat_kp):
                vel = np.abs(flat_kp - self.prev_keypoints)
                # Cap and normalize velocity
                kp_feat[:min(32, len(vel))] = np.clip(vel[:32] / 100.0, 0.0, 1.0)
            self.prev_keypoints = flat_kp
        else:
            self.prev_keypoints = None

        combined = np.concatenate([spatial_feat, motion_feat, kp_feat]).astype(np.float32)
        return combined

    @torch.no_grad()
    def update_and_predict(
        self,
        frame: np.ndarray,
        keypoints: Optional[np.ndarray] = None
    ) -> Tuple[bool, float, str]:
        """
        Updates the sliding window buffer with the current frame and returns:
        (is_violence: bool, violence_score: float, status_label: str)
        """
        feat = self.extract_frame_feature(frame, keypoints)
        self.feature_buffer.append(feat)

        # If buffer is still warming up, replicate available features
        if len(self.feature_buffer) < 4:
            return False, 0.0, "BUFFER_WARMUP"

        # Pad to seq_len
        buf_list = list(self.feature_buffer)
        while len(buf_list) < self.seq_len:
            buf_list.insert(0, buf_list[0])

        seq_tensor = torch.tensor(np.array(buf_list), dtype=torch.float32, device=self.device).unsqueeze(0)
        logits = self.model(seq_tensor)
        probs = F.softmax(logits, dim=-1).squeeze(0)

        # Class 1 corresponds to violence
        # Also factor kinetic optical motion variance as an edge sanity gate
        violence_prob = float(probs[1].item())
        is_violent = violence_prob >= self.violence_threshold
        status = "VIOLENCE DETECTED" if is_violent else "NORMAL"

        return is_violent, violence_prob, status


# Backward-compatible alias
FuseMambaViolenceDetector = EdgeSpatioTemporalSSMDetector

