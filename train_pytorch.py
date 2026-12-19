import os
import sys

# Đảm bảo hiển thị tiếng Việt trên Windows console không bị lỗi cp1252
if hasattr(sys.stdout, 'reconfigure'):
    try:
        sys.stdout.reconfigure(encoding='utf-8')
        sys.stderr.reconfigure(encoding='utf-8')
    except Exception:
        pass

import argparse
import csv
import json
import random
import time
import xml.etree.ElementTree as ET
from PIL import Image

import torch
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms.functional as F
from tqdm import tqdm
import cv2
import numpy as np

from vgg_frcnn import create_vgg16_model, load_model, MODEL_CONFIGS

# Mỗi mô hình (độc lập, giống bản gốc DL-RootAnatomy) có bảng nhãn riêng.
# 0 luôn là background trong torchvision detection.
MODE_CLASS_MAPS = {
    'root_stele': {'root': 1, 'stele': 2},
    'lm': {'lm': 1, 'late_metaxylem': 1},
}

CLASS_DISPLAY_NAMES = {
    'root': 'Rễ (Root)',
    'stele': 'Trung trụ (Stele)',
    'lm': 'Mạch gỗ muộn (LM)',
}


class RootAnatomyDataset(Dataset):
    """
    Dataset loader cho ảnh cắt ngang rễ và file nhãn PASCAL VOC XML.
    mode='root_stele': nhãn root, stele (mô hình 1)
    mode='lm'        : nhãn late metaxylem (mô hình 2)
    split='all' | 'train' | 'val'
    """
    def __init__(self, root_dir, mode='root_stele', train=False, split='all', val_ratio=0.2, seed=42):
        self.root_dir = os.path.abspath(root_dir)
        self.mode = mode
        self.train = train  # lật ngang ảnh (USE_FLIPPED như bản gốc)
        self.split = split
        self.class_map = MODE_CLASS_MAPS[mode]

        # 1. Tìm tất cả ảnh gốc trong thư mục datasets (loại trừ ground_truth)
        self.images_map = {}
        for r, _, files in os.walk(self.root_dir):
            if 'ground_truth' in r:
                continue
            for f in files:
                if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.tif')):
                    base_id = os.path.splitext(f)[0]
                    self.images_map[base_id] = os.path.join(r, f)

        # 2. Tìm tất cả file XML cho root_and_stele
        rs_dir = os.path.join(self.root_dir, 'ground_truth', 'root_and_stele')
        self.rs_xmls = {}
        if os.path.exists(rs_dir):
            for f in os.listdir(rs_dir):
                if f.endswith('.xml'):
                    self.rs_xmls[os.path.splitext(f)[0]] = os.path.join(rs_dir, f)

        # 3. Tìm tất cả file XML cho late metaxylem (lm)
        lm_dir = os.path.join(self.root_dir, 'ground_truth', 'lm')
        self.lm_xmls = {}
        if os.path.exists(lm_dir):
            for r, _, files in os.walk(lm_dir):
                for f in files:
                    if f.endswith('.xml'):
                        self.lm_xmls[os.path.splitext(f)[0]] = os.path.join(r, f)

        # 4. Lựa chọn mẫu dựa theo chế độ & chia tập train/val cố định seed
        xmls = self.rs_xmls if mode == 'root_stele' else self.lm_xmls
        all_samples = sorted(b for b in self.images_map if b in xmls)

        if split in ('train', 'val') and val_ratio > 0 and len(all_samples) > 1:
            shuffled = list(all_samples)
            random.Random(seed).shuffle(shuffled)
            val_count = max(1, int(round(len(shuffled) * val_ratio)))
            val_set = set(shuffled[:val_count])
            if split == 'val':
                self.samples = sorted(b for b in all_samples if b in val_set)
            else:
                self.samples = sorted(b for b in all_samples if b not in val_set)
        else:
            self.samples = all_samples

        print(f"[{mode.upper()} | {split.upper()}] Số ảnh sử dụng: {len(self.samples)} / {len(all_samples)}")

    def __len__(self):
        return len(self.samples)

    def _parse_xml(self, xml_path, target_w, target_h):
        boxes = []
        labels = []
        if not os.path.exists(xml_path):
            return boxes, labels
        try:
            tree = ET.parse(xml_path)
            root = tree.getroot()

            scale_x = 1.0
            scale_y = 1.0
            size_elem = root.find('size')
            if size_elem is not None:
                xml_w = float(size_elem.find('width').text)
                xml_h = float(size_elem.find('height').text)
                if xml_w > 0 and xml_h > 0:
                    scale_x = float(target_w) / xml_w
                    scale_y = float(target_h) / xml_h

            for obj in root.findall('object'):
                cname = obj.find('name').text.strip().lower()
                if cname in self.class_map:
                    cid = self.class_map[cname]
                    bnd = obj.find('bndbox')
                    xmin = max(0.0, float(bnd.find('xmin').text) * scale_x)
                    ymin = max(0.0, float(bnd.find('ymin').text) * scale_y)
                    xmax = min(float(target_w), float(bnd.find('xmax').text) * scale_x)
                    ymax = min(float(target_h), float(bnd.find('ymax').text) * scale_y)

                    if xmax > xmin + 2 and ymax > ymin + 2:
                        boxes.append([xmin, ymin, xmax, ymax])
                        labels.append(cid)
        except Exception:
            pass
        return boxes, labels

    def __getitem__(self, idx):
        base_id = self.samples[idx]
        img = Image.open(self.images_map[base_id]).convert("RGB")
        w, h = img.size

        xml_path = self.rs_xmls[base_id] if self.mode == 'root_stele' else self.lm_xmls[base_id]
        boxes, labels = self._parse_xml(xml_path, w, h)

        if len(boxes) == 0:
            boxes_tensor = torch.zeros((0, 4), dtype=torch.float32)
            labels_tensor = torch.zeros((0,), dtype=torch.int64)
            area = torch.zeros((0,), dtype=torch.float32)
        else:
            boxes_tensor = torch.as_tensor(boxes, dtype=torch.float32)
            labels_tensor = torch.as_tensor(labels, dtype=torch.int64)
            area = (boxes_tensor[:, 3] - boxes_tensor[:, 1]) * (boxes_tensor[:, 2] - boxes_tensor[:, 0])

        img_tensor = F.to_tensor(img)

        # Lật ngang ngẫu nhiên (data augmentation như bản gốc)
        if self.train and len(boxes_tensor) > 0 and torch.rand(1).item() < 0.5:
            img_tensor = img_tensor.flip(-1)
            boxes_tensor = boxes_tensor.clone()
            boxes_tensor[:, [0, 2]] = w - boxes_tensor[:, [2, 0]]

        target = {
            "boxes": boxes_tensor,
            "labels": labels_tensor,
            "image_id": torch.tensor([idx]),
            "area": area,
            "iscrowd": torch.zeros((len(labels_tensor),), dtype=torch.int64)
        }
        return img_tensor, target


def collate_fn(batch):
    return tuple(zip(*batch))


def compute_iou(box, boxes):
    """Tính IoU giữa 1 hộp [x1, y1, x2, y2] và mảng hộp (N, 4)."""
    if len(boxes) == 0:
        return np.zeros((0,), dtype=np.float32)
    ix1 = np.maximum(box[0], boxes[:, 0])
    iy1 = np.maximum(box[1], boxes[:, 1])
    ix2 = np.minimum(box[2], boxes[:, 2])
    iy2 = np.minimum(box[3], boxes[:, 3])

    iw = np.maximum(0.0, ix2 - ix1)
    ih = np.maximum(0.0, iy2 - iy1)
    inter = iw * ih

    area_a = max(0.0, (box[2] - box[0]) * (box[3] - box[1]))
    area_b = np.maximum(0.0, (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]))
    union = area_a + area_b - inter
    return np.where(union > 0, inter / union, 0.0)


def compute_ap_voc(recalls, precisions):
    """Tính Average Precision (AP) theo chuẩn PASCAL VOC (nội suy toàn điểm)."""
    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([0.0], precisions, [0.0]))
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


@torch.no_grad()
def evaluate_model(model, dataset, mode, device, iou_thresh=0.5, conf_thresh=0.8):
    """
    Đánh giá mô hình trên tập dataset:
      - Precision, Recall tại ngưỡng tin cậy conf_thresh (mặc định 0.8, giống khi chạy web)
      - AP@0.5 theo đường cong Precision-Recall đầy đủ (PASCAL VOC)
      - mAP@0.5 trung bình các lớp của mô hình
    """
    model.eval()
    cfg = MODEL_CONFIGS[mode]
    class_ids = list(range(1, len(cfg['classes'])))

    gt_by_cls = {cid: {} for cid in class_ids}
    preds_by_cls = {cid: [] for cid in class_ids}
    total_gt_by_cls = {cid: 0 for cid in class_ids}

    pbar = tqdm(range(len(dataset)), desc=f"Đánh giá [{mode}]", leave=False)
    for idx in pbar:
        img_tensor, target = dataset[idx]
        gt_boxes = target['boxes'].numpy()
        gt_labels = target['labels'].numpy()

        for cid in class_ids:
            mask = gt_labels == cid
            boxes_c = gt_boxes[mask]
            gt_by_cls[cid][idx] = boxes_c
            total_gt_by_cls[cid] += len(boxes_c)

        output = model([img_tensor.to(device)])[0]
        p_boxes = output['boxes'].cpu().numpy()
        p_labels = output['labels'].cpu().numpy()
        p_scores = output['scores'].cpu().numpy()

        for box, lbl, score in zip(p_boxes, p_labels, p_scores):
            lbl = int(lbl)
            if lbl in preds_by_cls:
                preds_by_cls[lbl].append((float(score), idx, box))

    class_results = []
    for cid in class_ids:
        cls_name = cfg['classes'][cid]
        total_gt = total_gt_by_cls[cid]
        preds = sorted(preds_by_cls[cid], key=lambda x: x[0], reverse=True)

        # 1. Tính AP@iou_thresh trên toàn bộ dự đoán
        matched_ap = {idx: np.zeros(len(boxes), dtype=bool) for idx, boxes in gt_by_cls[cid].items()}
        tp_list = np.zeros(len(preds), dtype=np.float32)
        fp_list = np.zeros(len(preds), dtype=np.float32)

        for i, (score, idx, box) in enumerate(preds):
            gt_boxes = gt_by_cls[cid][idx]
            ious = compute_iou(box, gt_boxes)
            if len(ious) > 0:
                best_j = int(np.argmax(ious))
                if ious[best_j] >= iou_thresh and not matched_ap[idx][best_j]:
                    tp_list[i] = 1.0
                    matched_ap[idx][best_j] = True
                else:
                    fp_list[i] = 1.0
            else:
                fp_list[i] = 1.0

        if total_gt > 0 and len(preds) > 0:
            tp_cum = np.cumsum(tp_list)
            fp_cum = np.cumsum(fp_list)
            recalls = tp_cum / float(total_gt)
            precisions = tp_cum / np.maximum(tp_cum + fp_cum, 1e-9)
            ap = compute_ap_voc(recalls, precisions)
        else:
            ap = 0.0

        # 2. Tính Precision & Recall tại ngưỡng conf_thresh (mặc định 0.8)
        matched_pr = {idx: np.zeros(len(boxes), dtype=bool) for idx, boxes in gt_by_cls[cid].items()}
        tp_conf = 0
        fp_conf = 0
        for score, idx, box in preds:
            if score < conf_thresh:
                continue
            gt_boxes = gt_by_cls[cid][idx]
            ious = compute_iou(box, gt_boxes)
            if len(ious) > 0:
                best_j = int(np.argmax(ious))
                if ious[best_j] >= iou_thresh and not matched_pr[idx][best_j]:
                    tp_conf += 1
                    matched_pr[idx][best_j] = True
                else:
                    fp_conf += 1
            else:
                fp_conf += 1

        precision = tp_conf / float(tp_conf + fp_conf) if (tp_conf + fp_conf) > 0 else 0.0
        recall = tp_conf / float(total_gt) if total_gt > 0 else 0.0

        class_results.append({
            'mode': mode,
            'class': cls_name,
            'display_name': CLASS_DISPLAY_NAMES.get(cls_name, cls_name),
            'gt_count': int(total_gt),
            'tp': int(tp_conf),
            'fp': int(fp_conf),
            'precision': round(precision * 100.0, 2),
            'recall': round(recall * 100.0, 2),
            'ap': round(ap * 100.0, 2),
        })

    map_val = float(np.mean([r['ap'] for r in class_results])) if class_results else 0.0
    return {
        'mode': mode,
        'num_images': len(dataset),
        'iou_thresh': iou_thresh,
        'conf_thresh': conf_thresh,
        'classes': class_results,
        'mAP': round(map_val, 2),
    }


def plot_loss_curves(output_dir):
    """Vẽ biểu đồ Loss của cả hai mô hình (root_stele và lm) từ file history_*.json."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    histories = {}
    for mode in ('root_stele', 'lm'):
        hist_path = os.path.join(output_dir, f'history_{mode}.json')
        if os.path.exists(hist_path):
            with open(hist_path, 'r', encoding='utf-8') as f:
                histories[mode] = json.load(f)

    if not histories:
        print("Chưa có file lịch sử Loss (history_*.json) để vẽ biểu đồ.")
        return None

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=180)
    fig.patch.set_facecolor('#FFFFFF')

    titles = {
        'root_stele': 'Mô hình 1: Nhận diện Rễ & Trung trụ (root_stele)',
        'lm': 'Mô hình 2: Nhận diện Mạch gỗ muộn (lm)',
    }
    colors = {
        'total': '#324B3E',
        'cls': '#527953',
        'box': '#D97706',
        'rpn': '#2AA7E6',
    }

    for ax, mode in zip(axes, ('root_stele', 'lm')):
        ax.set_facecolor('#FAF8F4')
        ax.grid(True, linestyle='--', alpha=0.45, color='#C9C1B0')
        ax.set_title(titles[mode], fontsize=10.5, fontweight='bold', color='#272D28', pad=10)
        ax.set_xlabel('Epoch', fontsize=9.5)
        ax.set_ylabel('Loss', fontsize=9.5)

        hist = histories.get(mode)
        if not hist:
            ax.text(0.5, 0.5, 'Chưa có dữ liệu huấn luyện', ha='center', va='center',
                    transform=ax.transAxes, color='#6E756C', fontsize=10)
            continue

        epochs = [h['epoch'] for h in hist]
        total_loss = [h['total_loss'] for h in hist]
        cls_loss = [h.get('cls_loss', 0.0) for h in hist]
        box_loss = [h.get('box_loss', 0.0) for h in hist]
        rpn_loss = [h.get('rpn_loss', 0.0) for h in hist]

        ax.plot(epochs, total_loss, color=colors['total'], linewidth=2.2, marker='o', markersize=3.5, label='Tổng Loss')
        ax.plot(epochs, cls_loss, color=colors['cls'], linewidth=1.3, linestyle='--', label='Loss phân loại (cls)')
        ax.plot(epochs, box_loss, color=colors['box'], linewidth=1.3, linestyle='--', label='Loss hộp (box)')
        ax.plot(epochs, rpn_loss, color=colors['rpn'], linewidth=1.3, linestyle=':', label='Loss RPN')

        best_idx = int(np.argmin(total_loss))
        ax.annotate(
            f"Min: {total_loss[best_idx]:.4f}\n(Epoch {epochs[best_idx]})",
            xy=(epochs[best_idx], total_loss[best_idx]),
            xytext=(0, 14),
            textcoords='offset points',
            ha='center',
            fontsize=8,
            color='#324B3E',
            fontweight='bold',
            arrowprops=dict(arrowstyle='->', color='#324B3E', lw=0.9),
        )
        ax.legend(fontsize=8.2, frameon=True, facecolor='#FFFFFF', edgecolor='#DFD9CC')

    fig.suptitle('Biểu đồ Loss trong quá trình huấn luyện hai mô hình Faster R-CNN (VGG-16)',
                 fontsize=12, fontweight='bold', color='#263A30', y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.94])

    chart_path = os.path.join(output_dir, 'training_loss_chart.png')
    plt.savefig(chart_path, dpi=180)
    plt.close(fig)
    print(f"--> Đã lưu biểu đồ Loss hai mô hình tại: {chart_path}")
    return chart_path


def save_evaluation_outputs(all_evals, output_dir):
    """In bảng Precision, Recall, AP, mAP ra màn hình và lưu CSV, JSON, PNG."""
    rows = []
    for ev in all_evals:
        for r in ev['classes']:
            rows.append(r)

    if not rows:
        print("Không có kết quả đánh giá nào để xuất bảng.")
        return

    overall_map = round(float(np.mean([r['ap'] for r in rows])), 2)
    overall_prec = round(float(np.mean([r['precision'] for r in rows])), 2)
    overall_rec = round(float(np.mean([r['recall'] for r in rows])), 2)

    iou_t = all_evals[0]['iou_thresh']
    conf_t = all_evals[0]['conf_thresh']

    # 1. In bảng ra màn hình console
    print("\n" + "=" * 82)
    print(f"  BẢNG ĐÁNH GIÁ MÔ HÌNH AI (IoU >= {iou_t:.1f}, Ngưỡng tin cậy >= {conf_t:.1f})")
    print("=" * 82)
    header = f"{'Mô hình':<12} | {'Lớp đối tượng':<22} | {'GT':>4} | {'Precision':>10} | {'Recall':>9} | {'AP@0.5':>9}"
    print(header)
    print("-" * 82)
    for r in rows:
        print(
            f"{r['mode']:<12} | {r['display_name']:<22} | {r['gt_count']:>4} | "
            f"{r['precision']:>9.2f}% | {r['recall']:>8.2f}% | {r['ap']:>8.2f}%"
        )
    print("-" * 82)
    for ev in all_evals:
        print(f"  mAP@0.5 mô hình [{ev['mode']}] ({ev['num_images']} ảnh đánh giá): {ev['mAP']:.2f}%")
    print(f"  mAP@0.5 TỔNG THỂ (trung bình cả 3 lớp)         : {overall_map:.2f}%")
    print("=" * 82)

    # 2. Lưu file CSV (utf-8-sig để mở trực tiếp bằng Excel không lỗi tiếng Việt)
    csv_path = os.path.join(output_dir, 'evaluation_metrics.csv')
    with open(csv_path, 'w', newline='', encoding='utf-8-sig') as f:
        writer = csv.writer(f)
        writer.writerow(['Mô hình', 'Lớp đối tượng', 'Số mẫu thật (GT)', 'Đoán đúng (TP)', 'Báo nhầm (FP)',
                         'Precision (%)', 'Recall (%)', 'AP@0.5 (%)'])
        for r in rows:
            writer.writerow([r['mode'], r['display_name'], r['gt_count'], r['tp'], r['fp'],
                             f"{r['precision']:.2f}", f"{r['recall']:.2f}", f"{r['ap']:.2f}"])
        writer.writerow(['Tổng hợp', 'mAP@0.5 toàn hệ thống', sum(r['gt_count'] for r in rows), '', '',
                         f"{overall_prec:.2f}", f"{overall_rec:.2f}", f"{overall_map:.2f}"])
    print(f"--> Đã lưu bảng CSV tại: {csv_path}")

    # 3. Lưu file JSON
    json_path = os.path.join(output_dir, 'evaluation_metrics.json')
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump({
            'iou_thresh': iou_t,
            'conf_thresh': conf_t,
            'models': all_evals,
            'overall': {
                'mean_precision': overall_prec,
                'mean_recall': overall_rec,
                'mAP': overall_map,
            },
            'evaluated_at': time.strftime("%Y-%m-%d %H:%M:%S"),
        }, f, indent=2, ensure_ascii=False)
    print(f"--> Đã lưu dữ liệu đánh giá JSON tại: {json_path}")

    # 4. Vẽ ảnh bảng để chèn trực tiếp vào báo cáo
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    col_labels = ['Mô hình', 'Lớp đối tượng', 'Số nhãn (GT)', 'Precision (%)', 'Recall (%)', 'AP@0.5 (%)']
    cell_text = [
        [r['mode'], r['display_name'], str(r['gt_count']),
         f"{r['precision']:.2f}%", f"{r['recall']:.2f}%", f"{r['ap']:.2f}%"]
        for r in rows
    ]
    cell_text.append([
        'Tổng thể', 'Trung bình (mAP@0.5)', str(sum(r['gt_count'] for r in rows)),
        f"{overall_prec:.2f}%", f"{overall_rec:.2f}%", f"{overall_map:.2f}%"
    ])

    fig, ax = plt.subplots(figsize=(10.5, 1.3 + 0.45 * len(cell_text)), dpi=180)
    ax.axis('off')
    fig.patch.set_facecolor('#FFFFFF')
    ax.set_title(
        f'Bảng đánh giá mô hình Faster R-CNN VGG-16 (IoU ≥ {iou_t:.1f}, Conf ≥ {conf_t:.1f})',
        fontsize=11.5, fontweight='bold', color='#263A30', pad=12
    )

    table = ax.table(cellText=cell_text, colLabels=col_labels, loc='center', cellLoc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(9.5)
    table.scale(1.0, 1.65)

    for (row_idx, col_idx), cell in table.get_celld().items():
        cell.set_edgecolor('#DFD9CC')
        if row_idx == 0:
            cell.set_facecolor('#324B3E')
            cell.set_text_props(color='#FFFFFF', fontweight='bold')
        elif row_idx == len(cell_text):
            cell.set_facecolor('#EEF2E8')
            cell.set_text_props(color='#263A30', fontweight='bold')
        else:
            cell.set_facecolor('#FAF8F4' if row_idx % 2 == 0 else '#FFFFFF')
            cell.set_text_props(color='#272D28')

    plt.tight_layout()
    table_img_path = os.path.join(output_dir, 'evaluation_table.png')
    plt.savefig(table_img_path, dpi=180, bbox_inches='tight')
    plt.close(fig)
    print(f"--> Đã lưu ảnh bảng đánh giá tại: {table_img_path}")


def run_report(dataset_dir, output_dir, device, val_ratio=0.2, seed=42, iou_thresh=0.5, conf_thresh=0.8):
    """Chạy báo cáo tổng hợp: vẽ biểu đồ Loss 2 mô hình và đánh giá Precision/Recall/AP/mAP."""
    os.makedirs(output_dir, exist_ok=True)
    plot_loss_curves(output_dir)

    all_evals = []
    for mode, cfg in MODEL_CONFIGS.items():
        model_path = os.path.join(output_dir, cfg['file'])
        if not os.path.exists(model_path):
            print(f"Bỏ qua đánh giá [{mode}]: chưa tìm thấy tệp {model_path}")
            continue
        val_ds = RootAnatomyDataset(dataset_dir, mode=mode, train=False, split='val',
                                    val_ratio=val_ratio, seed=seed)
        if len(val_ds) == 0:
            continue
        model = load_model(model_path, mode, device)
        ev = evaluate_model(model, val_ds, mode, device, iou_thresh=iou_thresh, conf_thresh=conf_thresh)
        all_evals.append(ev)

    if all_evals:
        save_evaluation_outputs(all_evals, output_dir)


def train_one_epoch(model, optimizer, data_loader, device, epoch):
    model.train()
    running_loss = 0.0
    running_cls = 0.0
    running_box = 0.0
    running_rpn = 0.0

    pbar = tqdm(data_loader, desc=f"Epoch {epoch:02d}", leave=True)
    for images, targets in pbar:
        images = list(image.to(device) for image in images)
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

        loss_dict = model(images, targets)
        losses = sum(loss for loss in loss_dict.values())

        optimizer.zero_grad()
        losses.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
        optimizer.step()

        loss_val = losses.item()
        cls_loss = loss_dict.get('loss_classifier', torch.tensor(0.0)).item()
        box_loss = loss_dict.get('loss_box_reg', torch.tensor(0.0)).item()
        rpn_loss = (
            loss_dict.get('loss_objectness', torch.tensor(0.0)).item()
            + loss_dict.get('loss_rpn_box_reg', torch.tensor(0.0)).item()
        )

        running_loss += loss_val
        running_cls += cls_loss
        running_box += box_loss
        running_rpn += rpn_loss

        pbar.set_postfix({
            'loss': f"{loss_val:.4f}",
            'cls': f"{cls_loss:.3f}",
            'box': f"{box_loss:.3f}",
            'lr': f"{optimizer.param_groups[0]['lr']:.6f}"
        })

    n = max(1, len(data_loader))
    return {
        'epoch': epoch,
        'total_loss': round(running_loss / n, 4),
        'cls_loss': round(running_cls / n, 4),
        'box_loss': round(running_box / n, 4),
        'rpn_loss': round(running_rpn / n, 4),
        'lr': optimizer.param_groups[0]['lr'],
    }


def run_inference_demo(model_dir, image_path, output_path="demo_result.jpg", score_thresh=0.8):
    """Chạy cả 2 mô hình (root_stele + lm) trên 1 ảnh và vẽ kết quả (giống demo.py gốc)."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Đang chạy kiểm thử với thiết bị: {device}")

    orig_img = cv2.imread(image_path)
    if orig_img is None:
        print(f"Không thể mở ảnh: {image_path}")
        return
    img_tensor = F.to_tensor(cv2.cvtColor(orig_img, cv2.COLOR_BGR2RGB)).unsqueeze(0).to(device)

    colors = {'root': (0, 200, 0), 'stele': (255, 120, 0), 'lm': (0, 0, 255)}
    count = 0
    for mode, cfg in MODEL_CONFIGS.items():
        path = os.path.join(model_dir, cfg['file'])
        if not os.path.exists(path):
            print(f"Bỏ qua {mode}: không thấy {path}")
            continue
        model = load_model(path, mode, device)
        with torch.no_grad():
            preds = model(img_tensor)[0]
        for box, label, score in zip(preds['boxes'].cpu().numpy(),
                                     preds['labels'].cpu().numpy(),
                                     preds['scores'].cpu().numpy()):
            if score < score_thresh:
                continue
            count += 1
            x1, y1, x2, y2 = map(int, box)
            c_name = cfg['classes'][label]
            color = colors.get(c_name, (255, 255, 255))
            cv2.rectangle(orig_img, (x1, y1), (x2, y2), color, 2)
            cv2.putText(orig_img, f"{c_name}: {score:.2f}", (x1, max(15, y1 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

    cv2.imwrite(output_path, orig_img)
    print(f"Đã phát hiện {count} đối tượng. Ảnh kết quả được lưu tại: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Huấn luyện Faster R-CNN VGG-16 cho Giải phẫu Rễ (DL-RootAnatomy)")
    parser.add_argument('--mode', type=str, default='root_stele', choices=['root_stele', 'lm'],
                        help="Mô hình cần train: root_stele (2 lớp) hoặc lm (1 lớp)")
    parser.add_argument('--dataset', type=str, default='datasets', help="Đường dẫn đến thư mục datasets")
    parser.add_argument('--epochs', type=int, default=25, help="Số vòng huấn luyện (mặc định 25)")
    parser.add_argument('--batch-size', type=int, default=1, help="Kích thước batch (mặc định 1, như bản gốc)")
    parser.add_argument('--lr', type=float, default=0.001, help="Learning rate (bản gốc 0.001)")
    parser.add_argument('--val-ratio', type=float, default=0.2, help="Tỉ lệ tập đánh giá validation (mặc định 0.2)")
    parser.add_argument('--seed', type=int, default=42, help="Seed chia tập train/val cố định")
    parser.add_argument('--iou-thresh', type=float, default=0.5, help="Ngưỡng IoU tính AP/mAP (mặc định 0.5)")
    parser.add_argument('--eval-conf', type=float, default=0.8, help="Ngưỡng tin cậy tính Precision/Recall (mặc định 0.8)")
    parser.add_argument('--output-dir', type=str, default='model', help="Thư mục lưu mô hình sau khi train")
    parser.add_argument('--device', type=str, default=None, help="cpu hoặc cuda (mặc định tự nhận diện)")
    parser.add_argument('--demo', type=str, default=None, help="Đường dẫn ảnh để chạy thử cả 2 mô hình")
    parser.add_argument('--report', action='store_true', help="Vẽ biểu đồ Loss và xuất bảng Precision/Recall/AP/mAP của 2 mô hình")

    args = parser.parse_args()
    device = torch.device(args.device) if args.device else torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    if args.demo:
        run_inference_demo(args.output_dir, args.demo)
        return

    if args.report:
        run_report(args.dataset, args.output_dir, device,
                   val_ratio=args.val_ratio, seed=args.seed,
                   iou_thresh=args.iou_thresh, conf_thresh=args.eval_conf)
        return

    cfg = MODEL_CONFIGS[args.mode]
    print("=" * 65)
    print(f"  DL-ROOTANATOMY: FASTER R-CNN VGG-16 (PYTORCH) - MODE: {args.mode}")
    print(f"  Thiết bị tính toán: {device}")
    if device.type == 'cuda':
        print(f"  Card đồ họa GPU: {torch.cuda.get_device_name(0)}")
    print("=" * 65)

    os.makedirs(args.output_dir, exist_ok=True)

    train_dataset = RootAnatomyDataset(args.dataset, mode=args.mode, train=True,
                                       split='train', val_ratio=args.val_ratio, seed=args.seed)
    val_dataset = RootAnatomyDataset(args.dataset, mode=args.mode, train=False,
                                     split='val', val_ratio=args.val_ratio, seed=args.seed)
    if len(train_dataset) == 0:
        print("Lỗi: Không tìm thấy dữ liệu ảnh hoặc file nhãn XML nào phù hợp!")
        return

    data_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,  # 0 để tránh lỗi multiprocessing trên Windows
        collate_fn=collate_fn
    )

    print("\nKhởi tạo mạng Faster R-CNN (VGG-16)...")
    model = create_vgg16_model(num_classes=len(cfg['classes']))
    model.to(device)

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(params, lr=args.lr, momentum=0.9, weight_decay=0.0001)
    # Giảm lr x0.1 ở ~2/3 quá trình train (bản gốc: GAMMA=0.1, STEPSIZE)
    lr_scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer, step_size=max(1, int(args.epochs * 2 / 3)), gamma=0.1)

    best_loss = float('inf')
    best_model_path = os.path.join(args.output_dir, cfg['file'])
    loss_history = []

    print(f"\nBắt đầu huấn luyện {args.epochs} Epochs...")
    start_time = time.time()

    for epoch in range(1, args.epochs + 1):
        stats = train_one_epoch(model, optimizer, data_loader, device, epoch)
        loss = stats['total_loss']
        loss_history.append(stats)
        lr_scheduler.step()

        print(
            f"  [Tổng kết Epoch {epoch:02d}/{args.epochs:02d}] "
            f"Loss: {loss:.4f} (cls: {stats['cls_loss']:.4f}, box: {stats['box_loss']:.4f}, rpn: {stats['rpn_loss']:.4f})"
        )

        if loss < best_loss:
            best_loss = loss
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'loss': best_loss,
                'classes': cfg['classes'],
            }, best_model_path)
            print(f"  --> Đã lưu mô hình tối ưu nhất tại: {best_model_path} (Loss: {best_loss:.4f})")

    total_time = time.time() - start_time

    # Lưu lịch sử Loss từng epoch để vẽ biểu đồ
    history_path = os.path.join(args.output_dir, f'history_{args.mode}.json')
    with open(history_path, 'w', encoding='utf-8') as f:
        json.dump(loss_history, f, indent=2, ensure_ascii=False)

    # Đánh giá nhanh mô hình tốt nhất vừa train trên tập Validation
    eval_summary = None
    if len(val_dataset) > 0:
        best_model = load_model(best_model_path, args.mode, device)
        eval_summary = evaluate_model(
            best_model, val_dataset, args.mode, device,
            iou_thresh=args.iou_thresh, conf_thresh=args.eval_conf
        )
        print(f"\n  [Đánh giá {args.mode} trên {eval_summary['num_images']} ảnh Validation]")
        for r in eval_summary['classes']:
            print(
                f"    - {r['display_name']:<20}: Precision={r['precision']:.2f}% | "
                f"Recall={r['recall']:.2f}% | AP@0.5={r['ap']:.2f}%"
            )
        print(f"    => mAP@0.5 ({args.mode}): {eval_summary['mAP']:.2f}%")

    print("\n" + "=" * 65)
    print("  HOÀN THÀNH HUẤN LUYỆN!")
    print(f"  Tổng thời gian: {total_time / 60:.2f} phút")
    print(f"  Mô hình đã lưu tại: {best_model_path}")
    print(f"  Lịch sử Loss đã lưu tại: {history_path}")
    print("=" * 65)

    # Metadata cho từng mô hình
    meta_path = os.path.join(args.output_dir, f'model_info_{args.mode}.json')
    with open(meta_path, 'w', encoding='utf-8') as f:
        json.dump({
            'model_name': cfg['file'],
            'framework': 'PyTorch Faster R-CNN (VGG-16)',
            'classes': cfg['classes'],
            'epochs': args.epochs,
            'train_images': len(train_dataset),
            'val_images': len(val_dataset),
            'best_loss': round(best_loss, 4),
            'evaluation': eval_summary,
            'trained_at': time.strftime("%Y-%m-%d %H:%M:%S")
        }, f, indent=2, ensure_ascii=False)


if __name__ == '__main__':
    main()
