import os
import cv2
import numpy as np
from py_sod_metrics import MAE, Fmeasure, Smeasure, Emeasure, WeightedFmeasure

PRED_DIR = "SaliencyMaps/HFCNet ORSSD/HFCNet ORSSD"
GT_DIR   = "dataset/ORSSD/test-labels"

mae = MAE()
fm = Fmeasure()
sm = Smeasure()
em = Emeasure()
wfm = WeightedFmeasure()

names = os.listdir(PRED_DIR)

for name in names:
    pred_path = os.path.join(PRED_DIR, name)
    gt_path = os.path.join(GT_DIR, name)

    if not os.path.exists(gt_path):
        continue

    pred = cv2.imread(pred_path, cv2.IMREAD_GRAYSCALE)
    gt   = cv2.imread(gt_path, cv2.IMREAD_GRAYSCALE)

    pred = pred.astype(np.float32) / 255.0
    gt   = gt.astype(np.float32) / 255.0

    mae.step(pred, gt)
    fm.step(pred, gt)
    sm.step(pred, gt)
    em.step(pred, gt)
    wfm.step(pred, gt)

print("MAE:", mae.get_results())
print("F-measure:", fm.get_results())
print("Weighted F-measure:", wfm.get_results())
print("S-measure:", sm.get_results())
print("E-measure:", em.get_results())
