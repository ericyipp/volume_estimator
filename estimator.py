import cv2
import numpy as np
import torch
from transformers import pipeline, DPTImageProcessor, DPTForDepthEstimation
from PIL import Image
import matplotlib.pyplot as plt
import logging
import os
import base64
import json
from typing import Dict, List, Optional, Tuple, Any
import openai
from io import BytesIO
from scipy import ndimage
from sklearn.decomposition import PCA

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class Estimator:
    def __init__(self, openai_api_key: str, device: Optional[str] = None):
        self.device = self._setup_device(device)
        self.openai_client = openai.OpenAI(api_key=openai_api_key)
        self.setup_models()
        self._setup_reference_objects()
        self._setup_typical_volumes()
        self._setup_typical_dimensions()

    def _setup_device(self, device: Optional[str] = None) -> str:
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info(f"Using device: {device}")
        return device

    def _setup_reference_objects(self):
        self.reference_objects = {
            'fork': {'length': 180, 'width': 25},
            'spoon': {'length': 170, 'width': 35},
            'knife': {'length': 220, 'width': 20},
            'chopsticks': {'length': 200, 'width': 8},
            'coin': {'diameter': 24.26},
            'credit_card': {'width': 85.60, 'height': 53.98},
            'bottle': {'height': 240, 'diameter': 65},
            'cup': {'height': 90, 'diameter': 75},
            'bowl': {'diameter': 180, 'height': 60},
            'plate': {'diameter': 250},
            'phone': {'length': 150, 'width': 75},
            'pen': {'length': 140, 'width': 8},
        }

    def _setup_typical_volumes(self):
        self.typical_volumes = {
            'burrito_bowl': {'min': 400, 'max': 700, 'typical': 550},
            'rice_bowl': {'min': 300, 'max': 600, 'typical': 450},
            'salad_bowl': {'min': 250, 'max': 500, 'typical': 350},
            'soup': {'min': 200, 'max': 500, 'typical': 350},
            'cereal': {'min': 200, 'max': 400, 'typical': 300},
            'pasta': {'min': 250, 'max': 500, 'typical': 375},
            'stir_fry': {'min': 300, 'max': 600, 'typical': 450},
            'standard_bowl': {'min': 250, 'max': 600, 'typical': 400},
            'small_bowl': {'min': 150, 'max': 350, 'typical': 250},
            'large_bowl': {'min': 400, 'max': 800, 'typical': 600},
            'plate': {'min': 200, 'max': 500, 'typical': 350},
            'cup': {'min': 150, 'max': 350, 'typical': 250},
        }

    def _setup_typical_dimensions(self):
        self.typical_dimensions = {
            'burrito_bowl': {'width': 180, 'height': 50, 'length': 180},
            'rice_bowl': {'width': 160, 'height': 45, 'length': 160},
            'salad_bowl': {'width': 200, 'height': 40, 'length': 200},
            'standard_bowl': {'width': 180, 'height': 60, 'length': 180},
            'small_bowl': {'width': 120, 'height': 40, 'length': 120},
            'large_bowl': {'width': 220, 'height': 70, 'length': 220},
            'plate': {'width': 250, 'height': 25, 'length': 250},
            'small_plate': {'width': 180, 'height': 20, 'length': 180},
            'takeout_box': {'width': 200, 'height': 50, 'length': 150},
            'clamshell': {'width': 230, 'height': 60, 'length': 180},
            'bento_box': {'width': 250, 'height': 40, 'length': 200},
            'pizza_box': {'width': 300, 'height': 40, 'length': 300},
            'pizza_box_large': {'width': 400, 'height': 40, 'length': 400},
        }

    def setup_models(self):
        try:
            logger.info("Loading depth estimation model...")
            self.depth_processor = DPTImageProcessor.from_pretrained("Intel/dpt-large")
            self.depth_model = DPTForDepthEstimation.from_pretrained("Intel/dpt-large")

            logger.info("Loading object detection model...")
            device_id = 0 if self.device == "cuda" else -1
            self.object_detector = pipeline(
                "object-detection",
                model="facebook/detr-resnet-50",
                device=device_id,
            )
            logger.info("Models loaded.")
        except Exception as e:
            logger.error(f"Model load error: {e}")
            raise
    def encode_image_for_openai(self, image: np.ndarray) -> str:
        pil_image = Image.fromarray(image)
        buffer = BytesIO()
        pil_image.save(buffer, format="JPEG", quality=95)
        image_base64 = base64.b64encode(buffer.getvalue()).decode("utf-8")
        return f"data:image/jpeg;base64,{image_base64}"

    def analyze_food_with_openai(self, image: np.ndarray) -> Dict[str, Any]:
        image_data = self.encode_image_for_openai(image)
        prompt = (
            "Return JSON describing the food scene. Keys: primary_food (string), "
            "food_category (string), estimated_servings (number), serving_size (small|medium|large|extra_large), "
            "food_characteristics {texture, density, thickness, spread}, reference_objects[], container_info {type, material, size, fullness, estimated_depth, shape, lid_present}, "
            "visual_volume_cues {food_height, food_spread, appears_to_be}, dimension_estimates {container_width_estimate, container_length_estimate, food_height_relative_to_container, aspect_ratio, perspective_angle}, "
            "context_clues[], quality_indicators {image_clarity, lighting, angle, occlusion}. "
            "Numbers must be numeric. JSON only."
        )
        try:
            resp = self.openai_client.chat.completions.create(
                model="gpt-4o",
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            {"type": "image_url", "image_url": {"url": image_data}},
                        ],
                    }
                ],
                max_tokens=1200,
                temperature=0.2,
            )
            content = resp.choices[0].message.content
            start_idx = content.find("{")
            end_idx = content.rfind("}") + 1
            if start_idx >= 0 and end_idx > start_idx:
                return json.loads(content[start_idx:end_idx])
        except Exception as e:
            logger.warning(f"OpenAI analysis fallback: {e}")
        return self._get_fallback_analysis()

    def get_dimension_estimate_from_openai(self, image: np.ndarray, food_analysis: Dict) -> Dict[str, Any]:
        image_data = self.encode_image_for_openai(image)
        container_info = food_analysis.get("container_info", {})
        food_type = food_analysis.get("primary_food", "unknown")
        prompt = (
            f"Estimate physical dimensions (mm) for the {food_type}. "
            f"Container: {container_info.get('type', 'unknown')} shape {container_info.get('shape', 'unknown')}. "
            "Return JSON with keys: estimated_width_mm, estimated_height_mm, estimated_length_mm (numbers), confidence (high|medium|low), reasoning, measurement_method. JSON only."
        )
        try:
            resp = self.openai_client.chat.completions.create(
                model="gpt-4o",
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            {"type": "image_url", "image_url": {"url": image_data}},
                        ],
                    }
                ],
                max_tokens=400,
                temperature=0.2,
            )
            content = resp.choices[0].message.content
            start_idx = content.find("{")
            end_idx = content.rfind("}") + 1
            if start_idx >= 0 and end_idx > start_idx:
                return json.loads(content[start_idx:end_idx])
        except Exception as e:
            logger.warning(f"OpenAI dimension fallback: {e}")
        return {
            "estimated_width_mm": None,
            "estimated_height_mm": None,
            "estimated_length_mm": None,
            "confidence": "low",
        }

    def calculate_dimensions_cv(
        self,
        image: np.ndarray,
        depth_map: np.ndarray,
        food_mask: np.ndarray,
        reference_info: Dict,
        openai_analysis: Dict,
    ) -> Tuple[float, float, float]:
        h, w = image.shape[:2]
        pixels_per_mm = reference_info.get(
            'pixels_per_mm', self._estimate_pixels_per_mm(image, openai_analysis.get('container_info', {}))
        )
        if np.sum(food_mask) == 0:
            return self._get_typical_dimensions(openai_analysis)

        contours, _ = cv2.findContours(food_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return self._get_typical_dimensions(openai_analysis)

        largest_contour = max(contours, key=cv2.contourArea)
        rect = cv2.minAreaRect(largest_contour)
        width_px, length_px = rect[1]
        if width_px > length_px:
            width_px, length_px = length_px, width_px

        points = np.column_stack(np.where(food_mask > 0))[:, ::-1]  # x,y
        if len(points) > 5:
            pca = PCA(n_components=2)
            t = pca.transform(pca.fit_transform(points))
            width_pca = np.ptp(t[:, 1])
            length_pca = np.ptp(t[:, 0])
        else:
            width_pca, length_pca = width_px, length_px

        container_shape = openai_analysis.get('container_info', {}).get('shape', 'unknown')
        if container_shape in ['round', 'circular', 'oval']:
            width_px = (width_px + width_pca) / 2
            length_px = (length_px + length_pca) / 2

        width_mm = width_px / pixels_per_mm
        length_mm = length_px / pixels_per_mm
        height_mm = self._calculate_height_from_depth(depth_map, food_mask, openai_analysis, pixels_per_mm)

        angle = openai_analysis.get('quality_indicators', {}).get('angle', 'unclear')
        if angle in ['angled', 'side_view']:
            width_mm, height_mm, length_mm = self._apply_perspective_correction(
                width_mm, length_mm, height_mm, angle, openai_analysis
            )
        return width_mm, height_mm, length_mm

    def _calculate_height_from_depth(self, depth_map: np.ndarray, food_mask: np.ndarray, openai_analysis: Dict, pixels_per_mm: float) -> float:
        if food_mask.shape != depth_map.shape:
            food_mask = cv2.resize(food_mask.astype(np.uint8), depth_map.shape[::-1], interpolation=cv2.INTER_NEAREST).astype(np.uint8)
        masked_depth = depth_map * food_mask
        valid = masked_depth[masked_depth > 0]
        if len(valid) == 0:
            height_map = {'very_low': 10, 'low': 20, 'medium': 35, 'high': 50, 'very_high': 70}
            fh = openai_analysis.get('visual_volume_cues', {}).get('food_height', 'medium')
            return height_map.get(fh, 35)

        est_depth = openai_analysis.get('container_info', {}).get('estimated_depth', 'medium')
        depth_mult = {'shallow': 0.7, 'medium': 1.0, 'deep': 1.3}
        height_ratio = openai_analysis.get('dimension_estimates', {}).get('food_height_relative_to_container', 0.7)
        cont_type = openai_analysis.get('container_info', {}).get('type', 'bowl')
        typical = {'bowl': 60, 'plate': 25, 'takeout_box': 50, 'clamshell': 60, 'pizza_box': 40}
        base = typical.get(cont_type, 50) * depth_mult.get(est_depth, 1.0)
        return base * height_ratio

    def _apply_perspective_correction(self, width: float, length: float, height: float, angle: str, analysis: Dict) -> Tuple[float, float, float]:
        if angle == 'top_down':
            return width, height, length
        perspective = analysis.get('dimension_estimates', {}).get('perspective_angle', 'slightly_angled')
        factors = {
            'slightly_angled': {'width': 1.05, 'length': 1.05, 'height': 0.95},
            'angled': {'width': 1.1, 'length': 1.15, 'height': 0.9},
            'side_view': {'width': 1.2, 'length': 1.3, 'height': 0.8},
        }.get(perspective, {'width': 1.0, 'length': 1.0, 'height': 1.0})
        return width * factors['width'], height * factors['height'], length * factors['length']

    def _get_typical_dimensions(self, analysis: Dict) -> Tuple[float, float, float]:
        food_category = analysis.get('food_category', 'unknown')
        container = analysis.get('container_info', {}).get('type', 'bowl')
        size = analysis.get('container_info', {}).get('size', 'medium')
        key = f"{food_category}_{container}" if food_category != 'unknown' else container
        dims = self.typical_dimensions.get(key) or self.typical_dimensions.get(container) or self.typical_dimensions['standard_bowl']
        mult = {'small': 0.7, 'medium': 1.0, 'large': 1.3, 'extra_large': 1.6}.get(size, 1.0)
        return dims['width'] * mult, dims['height'] * mult, dims['length'] * mult

    def combine_dimension_estimates(self, cv_dims: Tuple[float, float, float], openai_dims: Dict, analysis: Dict) -> Dict[str, Any]:
        cv_w, cv_h, cv_l = cv_dims
        final_w, final_h, final_l = cv_w, cv_h, cv_l
        confidence = 0.5
        if openai_dims.get('estimated_width_mm') and openai_dims.get('estimated_height_mm'):
            ow, oh, ol = openai_dims['estimated_width_mm'], openai_dims['estimated_height_mm'], openai_dims['estimated_length_mm']
            o_weight = {"high": 0.8, "medium": 0.6, "low": 0.3}.get(openai_dims.get('confidence', 'medium'), 0.6)
            cv_weight = 0.5
            total = o_weight + cv_weight
            final_w = (cv_w * cv_weight + ow * o_weight) / total
            final_h = (cv_h * cv_weight + oh * o_weight) / total
            final_l = (cv_l * cv_weight + ol * o_weight) / total
            confidence = min(total / 2, 0.9)

        t_w, t_h, t_l = self._get_typical_dimensions(analysis)
        final_w = np.clip(final_w, t_w * 0.5, t_w * 1.5)
        final_h = np.clip(final_h, t_h * 0.3, t_h * 1.7)
        final_l = np.clip(final_l, t_l * 0.5, t_l * 1.5)

        volume_mm3 = final_w * final_h * final_l
        volume_ml = volume_mm3 / 1000
        return {
            'width_mm': final_w,
            'height_mm': final_h,
            'length_mm': final_l,
            'volume_ml': volume_ml,
            'volume_mm3': volume_mm3,
            'confidence': confidence,
            'cv_dimensions': {'width': cv_w, 'height': cv_h, 'length': cv_l},
            'openai_dimensions': openai_dims,
        }

    def estimate_volume(self, image_path: str, use_openai: bool = True) -> Dict[str, Any]:
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image not found: {image_path}")

        image = self.load_image(image_path)
        openai_analysis = self.analyze_food_with_openai(image) if use_openai else self._get_fallback_analysis()
        detections = self.detect_objects(image)
        reference_info = self.find_reference_scale(detections, image, openai_analysis)
        depth_map = self.estimate_depth(image)
        food_mask = self._segment_food_region(image, depth_map, openai_analysis)

        cv_dimensions = self.calculate_dimensions_cv(image, depth_map, food_mask, reference_info, openai_analysis)
        openai_dimensions = self.get_dimension_estimate_from_openai(image, openai_analysis) if use_openai else {}
        dimension_results = self.combine_dimension_estimates(cv_dimensions, openai_dimensions, openai_analysis)

        cv_volume = self.calculate_volume_cv(image, depth_map, reference_info, openai_analysis)
        openai_volume_estimate = self.get_portion_size_estimate_from_openai(image, openai_analysis) if use_openai else {}
        traditional_volume, traditional_confidence = self.combine_estimates(cv_volume, openai_volume_estimate, reference_info, openai_analysis)

        results = {
            'dimensions': {
                'width_mm': dimension_results['width_mm'],
                'height_mm': dimension_results['height_mm'],
                'length_mm': dimension_results['length_mm'],
                'volume_from_dims_ml': dimension_results['volume_ml'],
                'confidence': dimension_results['confidence'],
            },
            'traditional_volume_ml': traditional_volume,
            'traditional_confidence': traditional_confidence,
            'best_volume_ml': (dimension_results['volume_ml'] + traditional_volume) / 2,
            'best_confidence': (dimension_results['confidence'] + traditional_confidence) / 2,
            'cv_volume': cv_volume,
            'openai_volume': openai_volume_estimate.get('estimated_volume_ml'),
            'cv_dimensions': dimension_results['cv_dimensions'],
            'openai_dimensions': dimension_results['openai_dimensions'],
            'openai_analysis': openai_analysis,
            'reference_info': reference_info,
            'detections': len(detections),
            'food_category': openai_analysis.get('food_category', 'unknown'),
            'container_type': openai_analysis.get('container_info', {}).get('type', 'unknown'),
            'method': 'hybrid_with_dimensions',
            'typical_range': self._get_typical_range(openai_analysis.get('food_category', 'unknown'), openai_analysis.get('container_info', {})),
        }

        logger.info("=== DIMENSION RESULTS ===")
        logger.info(f"Width: {dimension_results['width_mm']:.1f}mm")
        logger.info(f"Height: {dimension_results['height_mm']:.1f}mm")
        logger.info(f"Length: {dimension_results['length_mm']:.1f}mm")
        logger.info(f"Volume from dimensions: {dimension_results['volume_ml']:.1f}ml")
        logger.info(f"Traditional volume: {traditional_volume:.1f}ml")
        logger.info(f"Best estimate: {results['best_volume_ml']:.1f}ml")
        return results

    def visualize_results_with_dimensions(self, image_path: str, results: Dict[str, Any]):
        image = self.load_image(image_path)
        depth_map = self.estimate_depth(image)
        detections = self.detect_objects(image)
        food_mask = self._segment_food_region(image, depth_map, results['openai_analysis'])

        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        fig.suptitle('Food Volume & Dimension Analysis', fontsize=16, fontweight='bold')

        axes[0, 0].imshow(image)
        axes[0, 0].set_title('Original Image')
        axes[0, 0].axis('off')

        im = axes[0, 1].imshow(depth_map, cmap='plasma')
        axes[0, 1].set_title('Depth Map')
        axes[0, 1].axis('off')
        plt.colorbar(im, ax=axes[0, 1], fraction=0.046, pad=0.04)

        masked_image = image.copy()
        masked_image[food_mask == 0] = (masked_image[food_mask == 0] * 0.3).astype(masked_image.dtype)
        contours, _ = cv2.findContours(food_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            largest_contour = max(contours, key=cv2.contourArea)
            rect = cv2.minAreaRect(largest_contour)
            box = np.array(cv2.boxPoints(rect), dtype=np.int32)
            cv2.drawContours(masked_image, [box], 0, (0, 255, 0), 2)
        axes[0, 2].imshow(masked_image)
        axes[0, 2].set_title('Food Segmentation & Bounding Box')
        axes[0, 2].axis('off')

        image_with_boxes = image.copy()
        for det in detections:
            box = det['box']
            cv2.rectangle(image_with_boxes, (int(box['xmin']), int(box['ymin'])), (int(box['xmax']), int(box['ymax'])), (255, 0, 0), 2)
            cv2.putText(image_with_boxes, det['label'][:12], (int(box['xmin']), int(box['ymin']) - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
        axes[1, 0].imshow(image_with_boxes)
        axes[1, 0].set_title(f'Detected Objects ({len(detections)})')
        axes[1, 0].axis('off')

        dims = results['dimensions']
        dim_viz = np.ones((300, 400, 3), dtype=np.uint8) * 255
        scale = 0.5
        w, h, l = dims['width_mm'] * scale, dims['height_mm'] * scale, dims['length_mm'] * scale
        points = np.array([
            [200 - w/2, 150],
            [200 + w/2, 150],
            [200 + w/2, 150 - h],
            [200 - w/2, 150 - h],
            [200 - w/2 + l*0.5, 150 + l*0.5],
            [200 + w/2 + l*0.5, 150 + l*0.5],
            [200 + w/2 + l*0.5, 150 - h + l*0.5],
            [200 - w/2 + l*0.5, 150 - h + l*0.5],
        ], dtype=np.int32)
        edges = [(0,1), (1,2), (2,3), (3,0), (4,5), (5,6), (6,7), (7,4), (0,4), (1,5), (2,6), (3,7)]
        for e in edges:
            cv2.line(dim_viz, tuple(points[e[0]]), tuple(points[e[1]]), (0, 0, 0), 2)
        cv2.putText(dim_viz, f"W: {dims['width_mm']:.0f}mm", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
        cv2.putText(dim_viz, f"H: {dims['height_mm']:.0f}mm", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
        cv2.putText(dim_viz, f"L: {dims['length_mm']:.0f}mm", (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
        axes[1, 1].imshow(dim_viz)
        axes[1, 1].set_title('Estimated Dimensions (WxHxL)')
        axes[1, 1].axis('off')

        typical = results['typical_range']
        summary = (
            f"DIMENSIONS\n{dims['width_mm']:.1f} × {dims['height_mm']:.1f} × {dims['length_mm']:.1f} mm\n\n"
            f"VOLUME\nFrom Dimensions: {dims['volume_from_dims_ml']:.1f} ml\n"
            f"Traditional: {results['traditional_volume_ml']:.1f} ml\n"
            f"Best: {results['best_volume_ml']:.1f} ml\n"
            f"Confidence: {results['best_confidence']:.2f}\n\n"
            f"FOOD\nCategory: {results.get('food_category', 'Unknown')}\n"
            f"Container: {results.get('container_type', 'Unknown')}\n"
            f"Typical Range: {typical['min']:.0f}-{typical['max']:.0f} ml\n"
            f"Reference: {results['reference_info'].get('object_type', 'None')}"
        )
        axes[1, 2].text(0.05, 0.95, summary, fontsize=10, transform=axes[1, 2].transAxes, va='top', family='monospace', bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgray", alpha=0.5))
        axes[1, 2].set_title('Analysis Summary')
        axes[1, 2].axis('off')

        plt.tight_layout()
        plt.show()
        return fig

    def load_image(self, image_path: str) -> np.ndarray:
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Could not load image from {image_path}")
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    def detect_objects(self, image: np.ndarray) -> List[Dict]:
        pil_image = Image.fromarray(image)
        detections = self.object_detector(pil_image)
        keep = {'bowl','cup','fork','knife','spoon','bottle','wine glass','sandwich','orange','broccoli','carrot','hot dog','pizza','donut','cake','apple','banana','dining table','plate'}
        out = []
        for d in detections:
            label = d['label'].lower()
            score = d['score']
            if any(k in label for k in ['fork','knife','spoon','cup','bowl','plate']):
                if score > 0.5:
                    out.append(d)
            elif label in keep and score > 0.7:
                out.append(d)
        return out

    def find_reference_scale(self, detections: List[Dict], image: np.ndarray, openai_analysis: Dict) -> Dict[str, Any]:
        best = {'scale_factor': None, 'object_type': None, 'confidence': 0, 'pixels_per_mm': None, 'real_world_size_mm': None}
        for d in detections:
            label = d['label'].lower()
            box = d['box']
            score = d['score']
            if score < 0.6:
                continue
            width_px = box['xmax'] - box['xmin']
            height_px = box['ymax'] - box['ymin']
            s = self._calculate_scale_for_object(label, width_px, height_px, score)
            if s and s['confidence'] > best['confidence']:
                best = s
        if best['scale_factor'] is None:
            return self._estimate_scale_from_image(image, openai_analysis)
        return best

    def estimate_depth(self, image: np.ndarray) -> np.ndarray:
        pil_image = Image.fromarray(image)
        inputs = self.depth_processor(images=pil_image, return_tensors="pt")
        with torch.no_grad():
            outputs = self.depth_model(**inputs)
            predicted_depth = outputs.predicted_depth
        depth = predicted_depth.squeeze().cpu().numpy()
        depth = (depth - depth.min()) / (depth.max() - depth.min())
        h, w = image.shape[:2]
        if depth.shape != (h, w):
            depth = cv2.resize(depth, (w, h), interpolation=cv2.INTER_LINEAR)
        return depth

    def _estimate_pixels_per_mm(self, image: np.ndarray, container_info: Dict) -> float:
        h, w = image.shape[:2]
        ctype = container_info.get('type', 'bowl')
        csize = container_info.get('size', 'medium')
        widths = {
            'bowl': {'small': 120, 'medium': 180, 'large': 220, 'extra_large': 260},
            'plate': {'small': 180, 'medium': 250, 'large': 300, 'extra_large': 350},
            'container': {'small': 150, 'medium': 200, 'large': 250, 'extra_large': 300},
            'cup': {'small': 60, 'medium': 80, 'large': 100, 'extra_large': 120},
        }
        est_mm = widths.get(ctype, {}).get(csize, 200)
        est_px = w * 0.7
        return est_px / est_mm

    def _segment_food_region(self, image: np.ndarray, depth_map: np.ndarray, openai_analysis: Dict) -> np.ndarray:
        h, w = image.shape[:2]
        if depth_map.shape != (h, w):
            depth_map = cv2.resize(depth_map, (w, h), interpolation=cv2.INTER_LINEAR)
        hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
        depth_thr = np.percentile(depth_map, 70)
        depth_mask = depth_map > depth_thr
        v = hsv[:, :, 2]
        color_mask = (v > 30) & (v < 250)
        if color_mask.shape != depth_mask.shape:
            color_mask = cv2.resize(color_mask.astype(np.uint8), depth_mask.shape[::-1], interpolation=cv2.INTER_NEAREST).astype(bool)
        combined = depth_mask & color_mask
        Y, X = np.ogrid[:h, :w]
        cy, cx = h // 2, w // 2
        dist = np.sqrt((X - cx) ** 2 + (Y - cy) ** 2)
        center_w = 1 - (dist / np.sqrt(cx ** 2 + cy ** 2)) * 0.5
        weighted = combined * center_w
        kernel = np.ones((7, 7), np.uint8)
        food_mask = cv2.morphologyEx((weighted > 0.5).astype(np.uint8), cv2.MORPH_CLOSE, kernel)
        food_mask = cv2.morphologyEx(food_mask, cv2.MORPH_OPEN, kernel)
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(food_mask, connectivity=8)
        if num_labels > 1:
            largest = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
            food_mask = (labels == largest).astype(np.uint8)
        return food_mask

    def _calculate_scale_for_object(self, label: str, width_px: float, height_px: float, confidence: float) -> Optional[Dict]:
        def ar_ok(w, h, min_ar):
            return max(w, h) / max(1.0, min(w, h)) >= min_ar
        if 'fork' in label and ar_ok(width_px, height_px, 3):
            L = self.reference_objects['fork']['length']
            Lpx = max(width_px, height_px)
            return {'scale_factor': Lpx / L, 'object_type': 'fork', 'confidence': confidence * 0.9, 'pixels_per_mm': Lpx / L, 'real_world_size_mm': L}
        if 'spoon' in label and ar_ok(width_px, height_px, 2.5):
            L = self.reference_objects['spoon']['length']
            Lpx = max(width_px, height_px)
            return {'scale_factor': Lpx / L, 'object_type': 'spoon', 'confidence': confidence * 0.85, 'pixels_per_mm': Lpx / L, 'real_world_size_mm': L}
        if 'knife' in label and ar_ok(width_px, height_px, 4):
            L = self.reference_objects['knife']['length']
            Lpx = max(width_px, height_px)
            return {'scale_factor': Lpx / L, 'object_type': 'knife', 'confidence': confidence * 0.85, 'pixels_per_mm': Lpx / L, 'real_world_size_mm': L}
        if 'bowl' in label:
            D = self.reference_objects['bowl']['diameter']
            Dpx = max(width_px, height_px)
            ar = width_px / max(1.0, height_px)
            if 0.7 <= ar <= 1.4:
                return {'scale_factor': Dpx / D, 'object_type': 'bowl', 'confidence': confidence * 0.7, 'pixels_per_mm': Dpx / D, 'real_world_size_mm': D}
        if 'plate' in label:
            D = self.reference_objects['plate']['diameter']
            Dpx = max(width_px, height_px)
            return {'scale_factor': Dpx / D, 'object_type': 'plate', 'confidence': confidence * 0.75, 'pixels_per_mm': Dpx / D, 'real_world_size_mm': D}
        if 'cup' in label:
            D = self.reference_objects['cup']['diameter']
            dpx = min(width_px, height_px)
            return {'scale_factor': dpx / D, 'object_type': 'cup', 'confidence': confidence * 0.7, 'pixels_per_mm': dpx / D, 'real_world_size_mm': D}
        return None

    def _estimate_scale_from_image(self, image: np.ndarray, openai_analysis: Dict) -> Dict[str, Any]:
        pixels_per_mm = self._estimate_pixels_per_mm(image, openai_analysis.get('container_info', {}))
        h, w = image.shape[:2]
        return {'scale_factor': pixels_per_mm, 'object_type': 'image_estimation', 'confidence': 0.3, 'pixels_per_mm': pixels_per_mm, 'real_world_size_mm': w / pixels_per_mm}

    def _get_fallback_analysis(self) -> Dict[str, Any]:
        return {
            "primary_food": "unknown",
            "food_category": "mixed",
            "estimated_servings": 1,
            "serving_size": "medium",
            "food_characteristics": {"texture": "mixed", "density": "medium", "thickness": "medium", "spread": "normal"},
            "reference_objects": [],
            "container_info": {"type": "bowl", "material": "unknown", "size": "medium", "fullness": 70, "estimated_depth": "medium", "shape": "round", "lid_present": False},
            "visual_volume_cues": {"food_height": "medium", "food_spread": "normal", "appears_to_be": "single_layer"},
            "dimension_estimates": {"container_width_estimate": "medium", "container_length_estimate": "medium", "food_height_relative_to_container": 0.7, "aspect_ratio": "circular", "perspective_angle": "unclear"},
            "context_clues": [],
            "quality_indicators": {"image_clarity": "fair", "lighting": "fair", "angle": "unclear", "occlusion": "minimal"},
        }

    def calculate_volume_cv(self, image: np.ndarray, depth_map: np.ndarray, reference_info: Dict, openai_analysis: Dict) -> float:
        h, w = image.shape[:2]
        if depth_map.shape != (h, w):
            depth_map = cv2.resize(depth_map, (w, h), interpolation=cv2.INTER_LINEAR)
        food_char = openai_analysis.get('food_characteristics', {})
        container_info = openai_analysis.get('container_info', {})
        visual_cues = openai_analysis.get('visual_volume_cues', {})
        food_category = openai_analysis.get('food_category', 'unknown')
        pixels_per_mm = reference_info.get('pixels_per_mm', self._estimate_pixels_per_mm(image, container_info))
        food_mask = self._segment_food_region(image, depth_map, openai_analysis)
        if np.sum(food_mask) == 0:
            return self._get_typical_volume(food_category, container_info)
        area_px = np.sum(food_mask)
        area_mm2 = area_px / (pixels_per_mm ** 2)
        depth_mm = self._estimate_food_depth(depth_map, food_mask, food_char, visual_cues, container_info)
        base_mm3 = area_mm2 * depth_mm
        corrected = self._apply_volume_corrections(base_mm3, food_category, food_char, visual_cues, container_info)
        vol_ml = corrected / 1000
        vol_ml = self._sanity_check_volume(vol_ml, food_category, container_info)
        logger.info(f"CV Volume: {vol_ml:.1f}ml (area: {area_mm2:.0f}mm², depth: {depth_mm:.1f}mm)")
        return vol_ml

    def _estimate_food_depth(self, depth_map: np.ndarray, food_mask: np.ndarray, food_char: Dict, visual_cues: Dict, container_info: Dict) -> float:
        if food_mask.shape != depth_map.shape:
            food_mask = cv2.resize(food_mask.astype(np.uint8), depth_map.shape[::-1], interpolation=cv2.INTER_NEAREST).astype(np.uint8)
        masked = depth_map * food_mask
        valid = masked[masked > 0]
        if len(valid) == 0:
            return 20.0
        density = food_char.get('density', 'medium')
        food_height = visual_cues.get('food_height', 'medium')
        cont_depth = container_info.get('estimated_depth', 'medium')
        base_norm = np.median(valid) if density == 'liquid' else np.percentile(valid, 75)
        ranges = {'very_low': (5, 15), 'low': (10, 25), 'medium': (20, 40), 'high': (35, 60), 'very_high': (50, 80)}
        dmin, dmax = ranges.get(food_height, (20, 40))
        mult = {'shallow': 0.7, 'medium': 1.0, 'deep': 1.3}.get(cont_depth, 1.0)
        est = (dmin + base_norm * (dmax - dmin)) * mult
        texture = food_char.get('texture', 'mixed')
        if texture in ['smooth', 'liquid']:
            est *= 0.9
        elif texture in ['chunky', 'mixed']:
            est *= 1.1
        return float(np.clip(est, 5, 100))

    def _apply_volume_corrections(self, base_mm3: float, food_category: str, food_char: Dict, visual_cues: Dict, container_info: Dict) -> float:
        corrected = base_mm3
        density = food_char.get('density', 'medium')
        density_f = {'liquid': 1.0, 'loose': 0.7, 'packed': 0.85, 'dense': 0.95}
        corrected *= density_f.get(density, 0.85)
        spread = visual_cues.get('food_spread', 'normal')
        if spread == 'compact':
            corrected *= 0.9
        elif spread == 'spread_out':
            corrected *= 0.8
        try:
            fullness = float(container_info.get('fullness', 70)) / 100
        except (ValueError, TypeError):
            fullness = 0.7
        if fullness < 0.5:
            corrected *= 1.1
        elif fullness > 0.9:
            corrected *= 0.95
        category_c = {'burrito_bowl': 0.75, 'salad_bowl': 0.65, 'soup': 1.0, 'rice_bowl': 0.8, 'pasta': 0.85}
        corrected *= category_c.get(food_category, 1.0)
        return corrected

    def _sanity_check_volume(self, volume_ml: float, food_category: str, container_info: Dict) -> float:
        tr = self._get_typical_range(food_category, container_info)
        min_allowed, max_allowed = tr['min'] * 0.7, tr['max'] * 1.3
        if volume_ml < min_allowed:
            return min_allowed
        if volume_ml > max_allowed:
            return max_allowed
        return volume_ml

    def _get_typical_range(self, food_category: str, container_info: Dict) -> Dict[str, float]:
        if food_category in self.typical_volumes:
            base = self.typical_volumes[food_category]
        else:
            c = container_info.get('type', 'bowl')
            base = self.typical_volumes.get(c, self.typical_volumes['standard_bowl'])
        size = container_info.get('size', 'medium')
        mult = {'small': 0.7, 'medium': 1.0, 'large': 1.3, 'extra_large': 1.6}.get(size, 1.0)
        return {'min': base['min'] * mult, 'max': base['max'] * mult, 'typical': base['typical'] * mult}

    def _get_typical_volume(self, food_category: str, container_info: Dict) -> float:
        return self._get_typical_range(food_category, container_info)['typical']

    def get_portion_size_estimate_from_openai(self, image: np.ndarray, food_analysis: Dict) -> Dict[str, Any]:
        image_data = self.encode_image_for_openai(image)
        cinfo = food_analysis.get("container_info", {})
        prompt = (
            "Estimate volume in milliliters based on the image and typical servings for this food. "
            "Return JSON: estimated_volume_ml (number), confidence (high|medium|low), reasoning, typical_serving_range, adjustments_made[], comparison_basis. JSON only."
        )
        try:
            resp = self.openai_client.chat.completions.create(
                model="gpt-4o",
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            {"type": "image_url", "image_url": {"url": image_data}},
                        ],
                    }
                ],
                max_tokens=400,
                temperature=0.2,
            )
            content = resp.choices[0].message.content
            start_idx = content.find("{")
            end_idx = content.rfind("}") + 1
            if start_idx >= 0 and end_idx > start_idx:
                return json.loads(content[start_idx:end_idx])
        except Exception as e:
            logger.warning(f"OpenAI portion fallback: {e}")
        return {"estimated_volume_ml": None, "confidence": "low", "reasoning": "AI estimation failed"}

    def combine_estimates(self, cv_volume: float, openai_estimate: Dict, reference_info: Dict, openai_analysis: Dict) -> Tuple[float, float]:
        estimates, weights = [], []
        openai_volume = openai_estimate.get('estimated_volume_ml')
        food_category = openai_analysis.get('food_category', 'unknown')
        container_info = openai_analysis.get('container_info', {})
        if cv_volume > 0 and openai_volume and openai_volume > 0:
            disagreement = abs(cv_volume - openai_volume) / max(openai_volume, cv_volume)
            o_conf = {"high": 0.9, "medium": 0.75, "low": 0.5}.get(openai_estimate.get('confidence', 'medium'), 0.75)
            if o_conf < 0.6 or disagreement > 0.4:
                final_cv = self._sanity_check_volume(cv_volume, food_category, container_info)
                cv_conf = self.calculate_cv_confidence(reference_info, openai_analysis)
                return final_cv, min(cv_conf + 0.1, 0.85)
        if cv_volume > 0:
            cv_conf = self.calculate_cv_confidence(reference_info, openai_analysis) * 0.7
            estimates.append(cv_volume)
            weights.append(cv_conf)
        if openai_volume and openai_volume > 0:
            o_conf = {"high": 0.9, "medium": 0.75, "low": 0.5}.get(openai_estimate.get('confidence', 'medium'), 0.75)
            estimates.append(openai_volume)
            weights.append(o_conf)
        if not estimates:
            return self._get_typical_volume(food_category, container_info), 0.3
        total = sum(weights)
        if total > 0:
            weighted = sum(e * w for e, w in zip(estimates, weights)) / total
            combined_conf = min(total / len(estimates), 0.95)
        else:
            weighted = sum(estimates) / len(estimates)
            combined_conf = 0.5
        weighted = self._sanity_check_volume(weighted, food_category, container_info)
        return weighted, combined_conf

    def calculate_cv_confidence(self, reference_info: Dict, openai_analysis: Dict) -> float:
        conf = 0.2
        if reference_info.get('object_type') not in ['image_estimation', None]:
            conf += reference_info.get('confidence', 0) * 0.3
        q = openai_analysis.get('quality_indicators', {})
        if q.get('image_clarity') in ['excellent', 'good']:
            conf += 0.15
        if q.get('angle') == 'top_down':
            conf += 0.1
        if q.get('lighting') in ['excellent', 'good']:
            conf += 0.05
        return min(conf, 0.8)

    # Legacy compact visualizer retained for compatibility (bug fixed)
    def visualize_results(self, image_path: str, hybrid_results: Dict[str, Any], cv_only_results: Optional[Dict[str, Any]] = None):
        image = self.load_image(image_path)
        depth_map = self.estimate_depth(image)
        detections = self.detect_objects(image)
        image_with_boxes = image.copy()
        for det in detections:
            box = det['box']
            cv2.rectangle(image_with_boxes, (int(box['xmin']), int(box['ymin'])), (int(box['xmax']), int(box['ymax'])), (255, 0, 0), 2)
            cv2.putText(image_with_boxes, det['label'][:12], (int(box['xmin']), int(box['ymin']) - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
        fig, axes = plt.subplots(2, 2, figsize=(9, 6))
        fig.suptitle('Results + Depth Map', fontsize=16, fontweight='bold')
        axes[0, 0].imshow(image)
        axes[0, 0].set_title('Original Image')
        axes[0, 0].axis('off')
        im = axes[0, 1].imshow(depth_map, cmap='plasma')
        axes[0, 1].set_title('Depth Map')
        axes[0, 1].axis('off')
        plt.colorbar(im, ax=axes[0, 1], fraction=0.046, pad=0.04)
        axes[1, 0].imshow(image_with_boxes)
        axes[1, 0].set_title(f'Detected Objects ({len(detections)})')
        axes[1, 0].axis('off')
        cv_only_line = ""
        if cv_only_results:
            cv_only_line = f"CV-Only Result: {cv_only_results['volume_ml']:.1f} ml\n"
        if 'dimensions' in hybrid_results:
            dims = hybrid_results['dimensions']
            summary = (
                f"DIMENSIONS: {dims['width_mm']:.0f}×{dims['height_mm']:.0f}×{dims['length_mm']:.0f} mm\n"
                f"From dims: {dims['volume_from_dims_ml']:.1f} ml\n"
                f"Traditional: {hybrid_results.get('traditional_volume_ml', 'N/A')} ml\n"
                f"Best: {hybrid_results.get('best_volume_ml', 'N/A')} ml\n"
                f"{cv_only_line}Food: {hybrid_results.get('food_category', 'Unknown')} | Container: {hybrid_results.get('container_type', 'Unknown')}"
            )
        else:
            summary = (
                f"Best: {hybrid_results.get('best_volume_ml', 'N/A')} ml\n"
                f"{cv_only_line}Food: {hybrid_results.get('food_category', 'Unknown')} | Container: {hybrid_results.get('container_type', 'Unknown')}"
            )
        axes[1, 1].text(0.05, 0.95, summary, fontsize=11, transform=axes[1, 1].transAxes, va='top', family='monospace', bbox=dict(boxstyle='round,pad=0.3', facecolor='lightgray', alpha=0.5))
        axes[1, 1].set_title('Estimation Summary')
        axes[1, 1].axis('off')
        plt.tight_layout()
        plt.show()
        print("estimations:\n" + summary)
        return fig


def main():
    openai_api_key = os.getenv("OPENAI_API_KEY", "your-openai-api-key-here")
    if openai_api_key == "your-openai-api-key-here":
        print("Set OPENAI_API_KEY env var or update main().")
        return
    est = Estimator(openai_api_key)
    image_path = "path/to/your/food_image.jpg"
    if not os.path.exists(image_path):
        print(f"Image not found: {image_path}")
        return
    try:
        results = est.estimate_volume(image_path, use_openai=True)
        print("\nRESULTS")
        dims = results['dimensions']
        print(f"W×H×L: {dims['width_mm']:.1f} × {dims['height_mm']:.1f} × {dims['length_mm']:.1f} mm")
        print(f"From dims: {dims['volume_from_dims_ml']:.1f} ml")
        print(f"Traditional: {results['traditional_volume_ml']:.1f} ml")
        print(f"Best: {results['best_volume_ml']:.1f} ml (conf {results['best_confidence']:.2f})")
        print(f"Food: {results['food_category']} | Container: {results['container_type']}")
        est.visualize_results_with_dimensions(image_path, results)
    except Exception as e:
        logger.error(f"Estimation error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
