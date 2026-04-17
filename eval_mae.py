import os
import cv2
import numpy as np

PRED_DIR = "SaliencyMaps/HFCNet ORSSD/HFCNet ORSSD"
GT_DIR = "dataset/ORSSD/test-labels"

def mae(pred, gt):
    pred = pred.astype(np.float32) / 255.0
    gt = gt.astype(np.float32) / 255.0
    return np.mean(np.abs(pred - gt))

total_mae = 0
count = 0

for name in os.listdir(PRED_DIR):
    pred_path = os.path.join(PRED_DIR, name)
    gt_path = os.path.join(GT_DIR, name)

    if not os.path.exists(gt_path):
        continue

    pred = cv2.imread(pred_path, cv2.IMREAD_GRAYSCALE)
    gt = cv2.imread(gt_path, cv2.IMREAD_GRAYSCALE)

    if pred is None or gt is None:
        continue

    total_mae += mae(pred, gt)
    count += 1

print("Images evaluated:", count)
print("MAE:", total_mae / count)
