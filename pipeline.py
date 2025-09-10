import os
import cv2
import numpy as np
import torch
from typing import Dict, List, Tuple, Any, Optional
from transformers import pipeline, DPTImageProcessor, DPTForDepthEstimation
from PIL import Image
import matplotlib.pyplot as plt
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class FoodVolumeEstimator:
    def __init__(self, device: Optional[str] = None) -> None:
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._setup_models()
        self.reference_objects = {
            "coin": {"diameter": 24.26},
            "credit_card": {"width": 85.60, "height": 53.98},
            "fork": {"length": 180},
            "spoon": {"length": 160},
        }

    def _setup_models(self) -> None:
        try:
            self.depth_processor = DPTImageProcessor.from_pretrained("Intel/dpt-large")
            self.depth_model = DPTForDepthEstimation.from_pretrained("Intel/dpt-large")
            dev_id = 0 if self.device == "cuda" else -1
            self.object_detector = pipeline(
                task="object-detection",
                model="facebook/detr-resnet-50",
                device=dev_id,
            )
            self.segmentation_model = pipeline(
                task="image-segmentation",
                model="facebook/detr-resnet-50-panoptic",
                device=dev_id,
            )
            logger.info("Models loaded")
        except Exception as e:
            logger.error(f"Model load error: {e}")
            raise

    # -------------------- Public API --------------------
    def estimate_volume(self, image_path: str, food_type: Optional[str] = None) -> Dict[str, Any]:
        image = self._load_image(image_path)
        detections = self._detect_objects(image)
        px_per_mm = self._find_reference_scale(detections, image)
        segments = self._segment_food(image)
        depth = self._estimate_depth(image)
        vol_ml = self._calculate_volume(image, segments, depth, px_per_mm, food_type)
        return {
            "volume_ml": vol_ml,
            "confidence": self._calculate_confidence(detections, segments, px_per_mm),
            "reference_scale": px_per_mm,
            "food_segments": len(segments),
            "method": "hybrid_cv_pipeline",
        }

    def visualize_results(self, image_path: str, results: Dict[str, Any]) -> None:
        image = self._load_image(image_path)
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))

        axes[0, 0].imshow(image)
        axes[0, 0].set_title("Original Image")
        axes[0, 0].axis("off")

        depth = self._estimate_depth(image)
        axes[0, 1].imshow(depth, cmap="plasma")
        axes[0, 1].set_title("Depth Estimation")
        axes[0, 1].axis("off")

        dets = self._detect_objects(image)
        img_boxes = image.copy()
        for det in dets:
            box = det["box"]
            cv2.rectangle(
                img_boxes,
                (int(box["xmin"]), int(box["ymin"])),
                (int(box["xmax"]), int(box["ymax"])) ,
                (255, 0, 0),
                2,
            )
        axes[1, 0].imshow(img_boxes)
        axes[1, 0].set_title("Object Detection")
        axes[1, 0].axis("off")

        axes[1, 1].text(0.1, 0.8, f"Volume: {results['volume_ml']:.1f} ml", fontsize=14, transform=axes[1, 1].transAxes)
        axes[1, 1].text(0.1, 0.6, f"Confidence: {results['confidence']:.2f}", fontsize=12, transform=axes[1, 1].transAxes)
        axes[1, 1].text(0.1, 0.4, f"Food Segments: {results['food_segments']}", fontsize=12, transform=axes[1, 1].transAxes)
        axes[1, 1].text(0.1, 0.2, f"Pixels/mm: {results['reference_scale']:.3f}", fontsize=12, transform=axes[1, 1].transAxes)
        axes[1, 1].set_title("Results Summary")
        axes[1, 1].axis("off")

        plt.tight_layout()
        plt.show()

    # -------------------- Internals --------------------
    def _load_image(self, image_path: str) -> np.ndarray:
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Could not load image from {image_path}")
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    def _detect_objects(self, image: np.ndarray) -> List[Dict[str, Any]]:
        pil = Image.fromarray(image)
        dets = self.object_detector(pil)
        classes = {
            "bowl", "cup", "fork", "knife", "spoon", "bottle", "wine glass",
            "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza",
            "donut", "cake", "apple", "banana",
        }
        out: List[Dict[str, Any]] = []
        for d in dets:
            label = d["label"].lower()
            score = float(d["score"])
            if label in classes or score > 0.8:
                out.append(d)
        return out

    def _find_reference_scale(self, detections: List[Dict[str, Any]], image: np.ndarray) -> float:
        px_per_mm: Optional[float] = None
        for d in detections:
            label = d["label"].lower()
            box = d["box"]
            w = float(box["xmax"] - box["xmin"])  # px
            h = float(box["ymax"] - box["ymin"])  # px
            if "fork" in label and "fork" in self.reference_objects:
                L = self.reference_objects["fork"]["length"]
                px_per_mm = max(w, h) / L
                break
            if "spoon" in label and "spoon" in self.reference_objects:
                L = self.reference_objects["spoon"]["length"]
                px_per_mm = max(w, h) / L
                break
            if ("cup" in label) or ("bottle" in label):
                est_h_mm = 120.0
                px_per_mm = h / est_h_mm
                break
        if px_per_mm is None:
            logger.warning("No reference found; using default scale=1 px/mm")
            px_per_mm = 1.0
        return float(px_per_mm)

    def _segment_food(self, image: np.ndarray) -> List[Dict[str, Any]]:
        pil = Image.fromarray(image)
        segs = self.segmentation_model(pil)
        food: List[Dict[str, Any]] = []
        keywords = ("food", "bowl", "plate", "container", "box")
        for s in segs:
            label = s.get("label", "").lower()
            if any(k in label for k in keywords):
                food.append(s)
        return food

    def _estimate_depth(self, image: np.ndarray) -> np.ndarray:
        pil = Image.fromarray(image)
        inputs = self.depth_processor(images=pil, return_tensors="pt")
        with torch.no_grad():
            out = self.depth_model(**inputs)
        depth = out.predicted_depth.squeeze().cpu().numpy()
        depth = (depth - depth.min()) / (depth.max() - depth.min() + 1e-9)
        return depth

    def _calculate_volume(
        self,
        image: np.ndarray,
        food_segments: List[Dict[str, Any]],
        depth_map: np.ndarray,
        px_per_mm: float,
        food_type: Optional[str] = None,
    ) -> float:
        total = 0.0
        for seg in food_segments:
            mask = seg.get("mask")
            if mask is None:
                continue
            mask_arr = np.array(mask)
            if depth_map.shape != mask_arr.shape:
                depth_resized = cv2.resize(depth_map, (mask_arr.shape[1], mask_arr.shape[0]))
            else:
                depth_resized = depth_map
            masked = depth_resized * mask_arr
            total += self._calculate_segment_volume(masked, px_per_mm, food_type)
        return float(max(0.0, total))

    def _calculate_segment_volume(self, masked_depth: np.ndarray, px_per_mm: float, food_type: Optional[str] = None) -> float:
        px_per_mm = max(px_per_mm, 1e-6)
        valid = masked_depth[masked_depth > 0]
        if valid.size == 0:
            return 0.0
        area_px = float(np.sum(masked_depth > 0))
        area_mm2 = area_px / (px_per_mm ** 2)
        avg_norm_depth = float(np.mean(valid))
        est_depth_mm = avg_norm_depth * 50.0
        vol_mm3 = area_mm2 * est_depth_mm
        vol_ml = vol_mm3 / 1000.0
        if food_type:
            vol_ml *= self._density_factor(food_type)
        return float(max(0.0, vol_ml))

    def _density_factor(self, food_type: str) -> float:
        f = food_type.lower()
        table = {
            "rice": 0.8,
            "salad": 0.6,
            "soup": 1.0,
            "burger": 0.7,
            "fries": 0.5,
            "pasta": 0.8,
        }
        return table.get(f, 0.75)

    def _calculate_confidence(self, detections: List[Dict[str, Any]], food_segments: List[Dict[str, Any]], px_per_mm: float) -> float:
        conf = 0.5
        if px_per_mm and abs(px_per_mm - 1.0) > 1e-3:
            conf += 0.3
        if detections:
            conf += float(np.mean([float(d["score"]) for d in detections])) * 0.2
        if food_segments:
            conf += min(len(food_segments) * 0.1, 0.2)
        return float(min(conf, 1.0))


def main() -> None:
    est = FoodVolumeEstimator()
    image_path = "path/to/your/food/image.jpg"
    if not os.path.exists(image_path):
        print(f"Image not found: {image_path}")
        return
    try:
        results = est.estimate_volume(image_path, food_type="rice")
        print("Volume Estimation Results:")
        print(f"Estimated Volume: {results['volume_ml']:.1f} ml")
        print(f"Confidence: {results['confidence']:.2f}")
        print(f"Reference Scale Found: {'Yes' if abs(results['reference_scale'] - 1.0) > 1e-3 else 'No'}")
        est.visualize_results(image_path, results)
    except Exception as e:
        logger.error(f"Estimation error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
