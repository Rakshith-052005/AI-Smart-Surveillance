import os
import cv2
import numpy as np
import torch
import torch.nn as nn
from pathlib import Path


class ZeroDCENet(nn.Module):
    """
    Zero-Reference Deep Curve Estimation (Zero-DCE) Network.
    Estimates pixel-wise high-order illumination curves to enhance low-light images.
    """
    def __init__(self, num_filters: int = 32):
        super(ZeroDCENet, self).__init__()
        self.relu = nn.ReLU(inplace=True)

        self.e_conv1 = nn.Conv2d(3, num_filters, 3, 1, 1, bias=True)
        self.e_conv2 = nn.Conv2d(num_filters, num_filters, 3, 1, 1, bias=True)
        self.e_conv3 = nn.Conv2d(num_filters, num_filters, 3, 1, 1, bias=True)
        self.e_conv4 = nn.Conv2d(num_filters, num_filters, 3, 1, 1, bias=True)
        self.e_conv5 = nn.Conv2d(num_filters * 2, num_filters, 3, 1, 1, bias=True)
        self.e_conv6 = nn.Conv2d(num_filters * 2, num_filters, 3, 1, 1, bias=True)
        self.e_conv7 = nn.Conv2d(num_filters * 2, 24, 3, 1, 1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Feature extraction with symmetrical skip connections
        x1 = self.relu(self.e_conv1(x))
        x2 = self.relu(self.e_conv2(x1))
        x3 = self.relu(self.e_conv3(x2))
        x4 = self.relu(self.e_conv4(x3))

        x5 = self.relu(self.e_conv5(torch.cat([x3, x4], dim=1)))
        x6 = self.relu(self.e_conv6(torch.cat([x2, x5], dim=1)))
        a = torch.tanh(self.e_conv7(torch.cat([x1, x6], dim=1)))

        # 8 curve iterations for high dynamic range enhancement
        r1, r2, r3, r4, r5, r6, r7, r8 = torch.split(a, 3, dim=1)
        x = x + r1 * (torch.pow(x, 2) - x)
        x = x + r2 * (torch.pow(x, 2) - x)
        x = x + r3 * (torch.pow(x, 2) - x)
        x = x + r4 * (torch.pow(x, 2) - x)
        x = x + r5 * (torch.pow(x, 2) - x)
        x = x + r6 * (torch.pow(x, 2) - x)
        x = x + r7 * (torch.pow(x, 2) - x)
        enhanced = x + r8 * (torch.pow(x, 2) - x)

        return torch.clamp(enhanced, 0.0, 1.0)


class ZeroDCEEnhancer:
    """
    Inference wrapper for Zero-DCE real-time low-light enhancement.
    Supports edge devices with automatic low-light trigger.
    """
    def __init__(
        self,
        weights_path: str = None,
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
        low_light_threshold: float = 85.0
    ):
        self.device = torch.device(device)
        self.low_light_threshold = low_light_threshold

        if weights_path is None:
            # Default weights location
            default_path = Path(__file__).resolve().parent.parent / "models" / "zero_dce" / "zero_dce.pth"
            weights_path = str(default_path)

        self.weights_path = weights_path
        self.model = ZeroDCENet().to(self.device)
        self._load_weights()
        self.model.eval()

    def _load_weights(self):
        if not os.path.exists(self.weights_path):
            print(f"[Zero-DCE] Weights not found at {self.weights_path}. Downloading official weights...")
            os.makedirs(os.path.dirname(self.weights_path), exist_ok=True)
            import urllib.request
            url = "https://raw.githubusercontent.com/Li-Chongyi/Zero-DCE/master/Zero-DCE_code/snapshots/Epoch99.pth"
            urllib.request.urlretrieve(url, self.weights_path)
            print(f"[Zero-DCE] Downloaded weights to {self.weights_path}")

        state_dict = torch.load(self.weights_path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(state_dict)
        print(f"[Zero-DCE] Initialized model on {self.device} from {self.weights_path}")

    @staticmethod
    def calculate_brightness(frame: np.ndarray) -> float:
        """Calculates the average luminance of a BGR frame."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return float(np.mean(gray))

    def is_low_light(self, frame: np.ndarray) -> bool:
        """Determines if the frame has low illumination."""
        return self.calculate_brightness(frame) < self.low_light_threshold

    @torch.no_grad()
    def enhance(self, frame: np.ndarray, force: bool = False) -> tuple[np.ndarray, bool]:
        """
        Enhances a BGR OpenCV frame if it is dark or if force=True.
        Returns: (enhanced_bgr_frame, was_enhanced_boolean)
        """
        brightness = self.calculate_brightness(frame)
        if not force and brightness >= self.low_light_threshold:
            return frame, False

        h, w = frame.shape[:2]
        # Zero-DCE operates efficiently on standard or resized scales
        # Input normalization [0, 1] RGB
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        tensor = torch.from_numpy(rgb).float() / 255.0
        tensor = tensor.permute(2, 0, 1).unsqueeze(0).to(self.device)

        enhanced_tensor = self.model(tensor)

        # Back to BGR numpy uint8
        enhanced_np = enhanced_tensor.squeeze(0).permute(1, 2, 0).cpu().numpy()
        enhanced_np = np.clip(enhanced_np * 255.0, 0, 255).astype(np.uint8)
        enhanced_bgr = cv2.cvtColor(enhanced_np, cv2.COLOR_RGB2BGR)

        return enhanced_bgr, True

