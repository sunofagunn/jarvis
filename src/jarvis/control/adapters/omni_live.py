"""Real OmniParser V2 engine — YOLOv8 icon detector + Florence-2 captioner.

Uses the weights downloaded to ~/.jarvis/models/omniparser-v2/.

This engine is lazy-loading (~2-3s load on first call, ~0.6-1.2s per frame
thereafter on M1 Max CPU). Conforms to the OmniEngine protocol so the
RealOmniParser adapter can use it transparently.

Install: pip install ultralytics transformers Pillow supervision
Weights:  huggingface_hub.snapshot_download('microsoft/OmniParser-v2.0',
                                            local_dir='~/.jarvis/models/omniparser-v2')
"""
from __future__ import annotations
import io
import os
from pathlib import Path


DEFAULT_WEIGHTS_DIR = Path.home() / ".jarvis" / "models" / "omniparser-v2"


class LocalOmniEngine:
    """YOLO icon-detect + Florence-2 icon-caption, running on CPU by default.

    Conforms to OmniEngine.detect_in_image. Returns a list of dicts, each
    with {"label", "box": {x,y,w,h}, "confidence"} so the RealOmniParser
    adapter can pack them into DetectedElement.

    First call triggers lazy model load (2–5 s). Subsequent calls are fast.
    """

    def __init__(
        self,
        *,
        weights_dir: Path = DEFAULT_WEIGHTS_DIR,
        device: str = "cpu",
        conf_threshold: float = 0.05,
        iou_threshold: float = 0.5,
        caption_batch_size: int = 4,
        use_captioner: bool = False,   # Florence-2 has fragile compat with newer transformers
    ):
        self.weights_dir = Path(weights_dir)
        self.device = device
        self.conf = conf_threshold
        self.iou = iou_threshold
        self.batch_size = caption_batch_size
        self.use_captioner = use_captioner
        self._yolo = None
        self._proc = None
        self._captioner = None

        if not self.weights_dir.exists():
            raise FileNotFoundError(
                f"OmniParser weights not found at {self.weights_dir}. "
                f"Run: python -c \"from huggingface_hub import snapshot_download; "
                f"snapshot_download('microsoft/OmniParser-v2.0', "
                f"local_dir='{self.weights_dir}')\""
            )

    # --- lazy load ---
    def _ensure_loaded(self):
        if self._yolo is not None:
            return
        from ultralytics import YOLO
        yolo_path = self.weights_dir / "icon_detect" / "model.pt"
        if not yolo_path.exists():
            raise FileNotFoundError(f"YOLO weights missing at {yolo_path}")
        self._yolo = YOLO(str(yolo_path))

        if not self.use_captioner:
            return

        # Florence-2 captioner — has known compat issues with transformers 4.56+.
        # Opt in via use_captioner=True once transformers pins are resolved.
        from transformers import AutoProcessor, AutoModelForCausalLM
        caption_path = self.weights_dir / "icon_caption"
        if not caption_path.exists():
            raise FileNotFoundError(f"Florence-2 weights missing at {caption_path}")
        self._proc = AutoProcessor.from_pretrained(
            "microsoft/Florence-2-base-ft", trust_remote_code=True,
        )
        self._captioner = AutoModelForCausalLM.from_pretrained(
            str(caption_path), trust_remote_code=True,
        ).to(self.device).eval()

    # --- public ---
    def detect_in_image(self, png_bytes: bytes) -> list[dict]:
        """Run icon detection → caption each crop → return structured list."""
        self._ensure_loaded()

        from PIL import Image
        import numpy as np
        img = Image.open(io.BytesIO(png_bytes)).convert("RGB")
        W, H = img.size

        # 1) YOLO detection
        yolo_results = self._yolo.predict(
            img, conf=self.conf, iou=self.iou, verbose=False,
        )
        if not yolo_results or not yolo_results[0].boxes:
            return []

        boxes = yolo_results[0].boxes
        xyxy = boxes.xyxy.cpu().numpy()   # (N, 4) pixel coords
        confs = boxes.conf.cpu().numpy()  # (N,)

        # 2) Crop each detection and caption with Florence-2
        captions: dict[int, str] = {}
        if self.use_captioner and self._captioner is not None:
            crops = []
            for i in range(xyxy.shape[0]):
                x0, y0, x1, y1 = [int(round(v)) for v in xyxy[i]]
                x0 = max(0, x0); y0 = max(0, y0)
                x1 = min(W, x1); y1 = min(H, y1)
                if x1 <= x0 or y1 <= y0:
                    continue
                crops.append((i, img.crop((x0, y0, x1, y1))))

            task_prompt = "<CAPTION>"
            for batch_start in range(0, len(crops), self.batch_size):
                batch = crops[batch_start : batch_start + self.batch_size]
                if not batch:
                    continue
                try:
                    inputs = self._proc(
                        text=[task_prompt] * len(batch),
                        images=[c for _, c in batch],
                        return_tensors="pt",
                    )
                    import torch
                    with torch.no_grad():
                        gen = self._captioner.generate(
                            input_ids=inputs["input_ids"].to(self.device),
                            pixel_values=inputs["pixel_values"].to(self.device),
                            max_new_tokens=20,
                            do_sample=False,
                            num_beams=1,
                        )
                    texts = self._proc.batch_decode(gen, skip_special_tokens=True)
                    for (idx, _), txt in zip(batch, texts):
                        captions[idx] = (txt or "").strip()[:120]
                except Exception:
                    for idx, _ in batch:
                        captions.setdefault(idx, "icon")

        # 3) Build result rows
        out: list[dict] = []
        for i in range(xyxy.shape[0]):
            x0, y0, x1, y1 = [float(v) for v in xyxy[i]]
            label = captions.get(i) or f"element_{i}"
            out.append({
                "label": label,
                "box": {
                    "x": int(round(x0)),
                    "y": int(round(y0)),
                    "w": int(round(x1 - x0)),
                    "h": int(round(y1 - y0)),
                },
                "confidence": float(confs[i]),
            })
        return out
