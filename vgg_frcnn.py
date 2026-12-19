"""
Faster R-CNN backbone VGG-16 (không FPN) - tái cài đặt trên PyTorch theo cấu hình
của tf-faster-rcnn trong DL-RootAnatomy (bản gốc):
  - Backbone: VGG-16 conv1..conv5_3 (bỏ pool5) -> stride 16, 512 kênh
  - Anchor: scales [8,16,32] x stride 16 = [128,256,512], ratios [0.5,1,2]
  - Ảnh: cạnh ngắn 600, cạnh dài tối đa 1000
  - RoI 7x7 -> fc6/fc7 (4096) khởi tạo từ VGG-16 pretrained
  - Hai mô hình độc lập: 'root_stele' (2 lớp) và 'lm' (1 lớp)
"""
import torch
import torch.nn as nn
import torchvision
from torchvision.models import vgg16, VGG16_Weights
from torchvision.models.detection import FasterRCNN
from torchvision.models.detection.rpn import AnchorGenerator
from torchvision.ops import MultiScaleRoIAlign

MODEL_CONFIGS = {
    'root_stele': {
        'classes': ['__background__', 'root', 'stele'],
        'file': 'faster_rcnn_vgg16_root_stele.pth',
    },
    'lm': {
        'classes': ['__background__', 'lm'],
        'file': 'faster_rcnn_vgg16_lm.pth',
    },
}


class VGGBoxHead(nn.Module):
    """fc6 + fc7 của VGG-16 (4096-d), giống bản gốc."""
    def __init__(self, fc6, fc7):
        super().__init__()
        self.fc6 = fc6
        self.fc7 = fc7

    def forward(self, x):
        x = x.flatten(start_dim=1)
        x = torch.relu(self.fc6(x))
        x = torch.relu(self.fc7(x))
        return x


class VGGBoxPredictor(nn.Module):
    def __init__(self, in_channels, num_classes):
        super().__init__()
        self.cls_score = nn.Linear(in_channels, num_classes)
        self.bbox_pred = nn.Linear(in_channels, num_classes * 4)
        nn.init.normal_(self.cls_score.weight, std=0.01)
        nn.init.normal_(self.bbox_pred.weight, std=0.001)
        nn.init.zeros_(self.cls_score.bias)
        nn.init.zeros_(self.bbox_pred.bias)

    def forward(self, x):
        return self.cls_score(x), self.bbox_pred(x)


def create_vgg16_model(num_classes, pretrained=True):
    """num_classes bao gồm cả background."""
    weights = VGG16_Weights.IMAGENET1K_V1 if pretrained else None
    vgg = vgg16(weights=weights)

    # features[:-1] bỏ maxpool cuối -> stride 16, đầu ra conv5_3 (512 kênh)
    backbone = nn.Sequential(*list(vgg.features.children())[:-1])
    backbone.out_channels = 512
    # Giống bản gốc: cố định conv1, conv2 (10 lớp đầu)
    for layer in list(backbone.children())[:10]:
        for p in layer.parameters():
            p.requires_grad = False

    anchor_generator = AnchorGenerator(
        sizes=((128, 256, 512),),
        aspect_ratios=((0.5, 1.0, 2.0),),
    )
    roi_pooler = MultiScaleRoIAlign(featmap_names=['0'], output_size=7, sampling_ratio=2)

    box_head = VGGBoxHead(vgg.classifier[0], vgg.classifier[3])
    box_predictor = VGGBoxPredictor(4096, num_classes)

    model = FasterRCNN(
        backbone,
        num_classes=None,
        min_size=600, max_size=1000,
        rpn_anchor_generator=anchor_generator,
        box_roi_pool=roi_pooler,
        box_head=box_head,
        box_predictor=box_predictor,
        rpn_pre_nms_top_n_train=12000, rpn_post_nms_top_n_train=2000,
        rpn_pre_nms_top_n_test=6000, rpn_post_nms_top_n_test=300,
        rpn_nms_thresh=0.7,
        rpn_fg_iou_thresh=0.7, rpn_bg_iou_thresh=0.3,
        rpn_batch_size_per_image=256,
        box_batch_size_per_image=128,
        box_fg_iou_thresh=0.5, box_bg_iou_thresh=0.5,
        box_score_thresh=0.05, box_nms_thresh=0.3,
        box_detections_per_img=100,
    )
    return model


def load_model(path, mode, device):
    """Nạp checkpoint cho 1 mô hình ('root_stele' hoặc 'lm')."""
    cfg = MODEL_CONFIGS[mode]
    model = create_vgg16_model(len(cfg['classes']), pretrained=False)
    ckpt = torch.load(path, map_location=device)
    model.load_state_dict(ckpt['model_state_dict'] if 'model_state_dict' in ckpt else ckpt)
    model.to(device).eval()
    return model

