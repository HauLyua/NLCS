@echo off
chcp 65001 >nul
echo ========================================================
echo   HUAN LUYEN 2 MO HINH FASTER R-CNN VGG-16 (PYTORCH)
echo   De tai: Root Anatomy Using Faster R-CNN
echo ========================================================
echo.

echo [1/3] Mo hinh root + stele ...
python train_pytorch.py --mode root_stele --epochs 25 --batch-size 1 --lr 0.001 --output-dir model

echo.
echo [2/3] Mo hinh late metaxylem (lm) ...
python train_pytorch.py --mode lm --epochs 25 --batch-size 1 --lr 0.001 --output-dir model

echo.
echo [3/3] Xuat bieu do Loss va bang danh gia Precision / Recall / AP / mAP ...
python train_pytorch.py --report --output-dir model

echo.
echo ========================================================
echo   Hoan tat! Cac tep ket qua duoc luu trong thu muc model:
echo     - faster_rcnn_vgg16_root_stele.pth
echo     - faster_rcnn_vgg16_lm.pth
echo     - training_loss_chart.png     (Bieu do Loss 2 mo hinh)
echo     - evaluation_table.png        (Anh bang Precision/Recall/AP/mAP)
echo     - evaluation_metrics.csv      (Bang so lieu Excel)
echo   Khoi dong Web bang run_web.bat de kiem tra.
echo ========================================================
pause
