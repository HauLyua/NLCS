import os
import sys
import cv2
import numpy as np
import base64
import json

# Đảm bảo console Windows xử lý đúng UTF-8
try:
    if sys.platform == 'win32':
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
        sys.stderr.reconfigure(encoding='utf-8', errors='replace')
except Exception:
    pass

# Path to datasets & models
DATASET_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'datasets'))
MODEL_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'model'))


class RootAnatomyAnalyzer:
    def __init__(self):
        # Hai mô hình Faster R-CNN VGG-16 độc lập (giống DL-RootAnatomy gốc):
        #   'root_stele' -> root, stele ; 'lm' -> late metaxylem
        self.pytorch_model = None  # dict {mode: model}, None nếu chưa nạp được
        self.pytorch_device = None
        self._init_pytorch_model()

    def _init_pytorch_model(self):
        """Nạp 2 mô hình Faster R-CNN VGG-16 từ thư mục model."""
        try:
            import torch
            parent = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
            if parent not in sys.path:
                sys.path.insert(0, parent)
            from vgg_frcnn import load_model, MODEL_CONFIGS

            self.pytorch_device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            models = {}
            for mode, cfg in MODEL_CONFIGS.items():
                path = os.path.join(MODEL_DIR, cfg['file'])
                if not os.path.exists(path):
                    print(f"Chưa tìm thấy mô hình '{mode}': {path}")
                    continue
                models[mode] = load_model(path, mode, self.pytorch_device)
                print(f"Đã nạp mô hình VGG-16 '{mode}' từ {path} ({self.pytorch_device})")
            self.pytorch_model = models or None
        except Exception as e:
            print(f"Không thể nạp mô hình PyTorch: {e}")
            self.pytorch_model = None

    def _predict_pytorch(self, img, score_thresh=0.8):
        """
        Chạy lần lượt 2 mô hình (root_stele, lm) rồi ghép kết quả, như demo.py gốc.
        Ngưỡng tin cậy mặc định 0.8 (CONF_THRESH của bản gốc).
        """
        if self.pytorch_model is None:
            return []
        try:
            import torch
            import torchvision.transforms.functional as F
            from vgg_frcnn import MODEL_CONFIGS

            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img_tensor = F.to_tensor(img_rgb).unsqueeze(0).to(self.pytorch_device)

            detections = []
            for mode, model in self.pytorch_model.items():
                classes = MODEL_CONFIGS[mode]['classes']
                with torch.no_grad():
                    preds = model(img_tensor)[0]
                for box, label, score in zip(preds['boxes'].cpu().numpy(),
                                             preds['labels'].cpu().numpy(),
                                             preds['scores'].cpu().numpy()):
                    if score >= score_thresh and 0 < label < len(classes):
                        detections.append({
                            'class': classes[label],
                            'bbox': [float(box[0]), float(box[1]), float(box[2]), float(box[3])],
                            'score': float(score)
                        })
            return detections
        except Exception as e:
            print(f"Lỗi khi suy luận PyTorch: {e}")
            return []

    def analyze_image(self, img_path, orig_filename=None, score_thresh=0.8):
        """
        Phân tích ảnh mặt cắt ngang rễ cây thuần túy bằng mô hình học sâu Faster R-CNN:
        - Không sử dụng nhãn ground truth hoặc thuật toán hình thái học / bounding box giả làm nguồn dự phòng.
        - Ngưỡng tin cậy: score_thresh=0.5 (đồng nhất với --demo).
        - Toàn bộ phép đo giải phẫu định lượng theo đơn vị pixel (px):
          + RD (Root Diameter): Đường kính rễ (pixel)
          + SD (Stele Diameter): Đường kính trung trụ (pixel)
          + SD:RD (%): Tỉ lệ phần trăm trung trụ trên rễ
          + LMXNo: Số lượng mạch gỗ muộn
          + LMXD: Đường kính trung bình mạch gỗ muộn (pixel)
        """
        img = cv2.imread(img_path)
        if img is None:
            raise ValueError("Không thể đọc tệp ảnh. Tệp có thể bị hỏng hoặc không đúng định dạng ảnh.")

        if self.pytorch_model is None:
            raise RuntimeError("Mô hình học sâu Faster R-CNN chưa được nạp. Không sử dụng nguồn dự phòng hoặc dữ liệu giả.")

        h, w = img.shape[:2]

        # Dự đoán trực tiếp từ mô hình Faster R-CNN với ngưỡng tin cậy 0.5 (đồng nhất với --demo)
        detections = self._predict_pytorch(img, score_thresh=score_thresh)
        device_str = "GPU CUDA" if self.pytorch_device and self.pytorch_device.type == "cuda" else "CPU"
        detection_source = f"Faster R-CNN VGG-16 x2 ({device_str})"

        # Trích xuất các đối tượng từ kết quả thực của mô hình (không tự sinh hộp giả)
        root_dets = [d for d in detections if d['class'] == 'root']
        stele_dets = [d for d in detections if d['class'] == 'stele']
        lm_dets = [d for d in detections if d['class'] == 'lm']

        # 1. Đường kính & Diện tích rễ (px, px²)
        if root_dets:
            # Chọn bounding box có score cao nhất nếu có nhiều dự đoán
            root_dets.sort(key=lambda d: d['score'], reverse=True)
            rb = root_dets[0]['bbox']
            rd_px = ((rb[2] - rb[0]) + (rb[3] - rb[1])) / 2.0
            root_area_px2 = (rb[2] - rb[0]) * (rb[3] - rb[1])
        else:
            rd_px = 0.0
            root_area_px2 = 0.0

        # 2. Đường kính & Diện tích trung trụ (px, px²)
        if stele_dets:
            # Chọn bounding box có score cao nhất nếu có nhiều dự đoán
            stele_dets.sort(key=lambda d: d['score'], reverse=True)
            sb = stele_dets[0]['bbox']
            sd_px = ((sb[2] - sb[0]) + (sb[3] - sb[1])) / 2.0
            stele_area_px2 = (sb[2] - sb[0]) * (sb[3] - sb[1])
        else:
            sd_px = 0.0
            stele_area_px2 = 0.0

        # 3. Tỉ lệ đường kính & tỉ lệ diện tích trung trụ / rễ (%)
        sd_rd_ratio = (sd_px / rd_px * 100.0) if rd_px > 0 else 0.0
        stele_root_area_ratio = (stele_area_px2 / root_area_px2 * 100.0) if root_area_px2 > 0 else 0.0

        # Bổ sung diện tích cho từng vùng phát hiện
        for det in detections:
            b = det['bbox']
            det['area_px2'] = round(max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1]), 1)

        # 4. Late Metaxylem Count (LMXNo) & Average Diameter (LMXD) theo pixel
        lm_count = len(lm_dets)
        if lm_count > 0:
            lm_diameters_px = [((b['bbox'][2] - b['bbox'][0]) + (b['bbox'][3] - b['bbox'][1])) / 2.0 for b in lm_dets]
            lmxd_px = float(np.mean(lm_diameters_px))
        else:
            lmxd_px = 0.0

        # Vẽ kết quả thực lên ảnh (Annotated Image)
        annotated_img = img.copy()

        # Bảng màu chuẩn:
        # - Root: Cam (#FF6B35)
        # - Stele: Vàng (#FFD23F)
        # - LM: Xanh da trời (#38BDF8)
        colors = {
            'root': (53, 107, 255),
            'stele': (63, 210, 255),
            'lm': (248, 189, 56)
        }
        labels = {
            'root': 'Root',
            'stele': 'Stele',
            'lm': 'LM'
        }

        for det in detections:
            cls = det['class']
            color = colors.get(cls, (255, 255, 255))
            b = [int(v) for v in det['bbox']]

            # Giới hạn bbox trong kích thước ảnh
            b[0] = max(0, min(w - 1, b[0]))
            b[1] = max(0, min(h - 1, b[1]))
            b[2] = max(0, min(w - 1, b[2]))
            b[3] = max(0, min(h - 1, b[3]))

            # Độ dày nét vẽ tương ứng với kích thước ảnh
            thickness = max(2, int(min(w, h) / 350))
            cv2.rectangle(annotated_img, (b[0], b[1]), (b[2], b[3]), color, thickness)

            # Thẻ nhãn
            label_text = f"{labels.get(cls, cls)}: {det['score']:.2f}"
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = max(0.45, min(w, h) / 1400)
            text_thickness = max(1, int(thickness / 2))
            (tw, th_box), _ = cv2.getTextSize(label_text, font, font_scale, text_thickness)

            ty1 = max(0, b[1] - th_box - 6)
            ty2 = b[1]
            tx2 = min(w, b[0] + tw + 8)
            cv2.rectangle(annotated_img, (b[0], ty1), (tx2, ty2), color, -1)
            cv2.putText(annotated_img, label_text, (b[0] + 4, ty2 - 4), font, font_scale, (255, 255, 255), text_thickness, cv2.LINE_AA)

        # Chuyển ảnh annotated sang Base64
        _, buffer = cv2.imencode('.jpg', annotated_img, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        b64_img = base64.b64encode(buffer).decode('utf-8')

        measurements = {
            'root_area_px2': round(root_area_px2, 1),
            'stele_area_px2': round(stele_area_px2, 1),
            'stele_root_area_ratio_pct': round(stele_root_area_ratio, 2),
            'root_diameter_px': round(rd_px, 2),
            'stele_diameter_px': round(sd_px, 2),
            'stele_root_ratio_pct': round(sd_rd_ratio, 2),
            'lm_count': lm_count,
            'lm_avg_diameter_px': round(lmxd_px, 2),
            'image_width': w,
            'image_height': h
        }

        return {
            'success': True,
            'detection_source': detection_source,
            'detections': detections,
            'measurements': measurements,
            'annotated_image': f"data:image/jpeg;base64,{b64_img}"
        }