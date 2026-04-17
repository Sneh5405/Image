import sys, os
sys.path.append(os.path.abspath("."))
import argparse
import os
import cv2
import torch
import numpy as np


from HFCNet.model.model import HFCNet
from HFCNet.util import transform, config

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, required=True)
    parser.add_argument('--image', type=str, required=True)
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    cfg = config.load_cfg_from_cfg_file('HFCNet/config/dataset_o.yaml')

    model = HFCNet(cfg)
    checkpoint = torch.load(args.model, map_location='cpu')
    model.load_state_dict(checkpoint['model'])
    model.to(device)
    model.eval()

    value_scale = 255
    mean = [0.485 * value_scale, 0.456 * value_scale, 0.406 * value_scale]
    std = [0.229 * value_scale, 0.224 * value_scale, 0.225 * value_scale]

    img = cv2.imread(args.image)
    h, w = img.shape[:2]
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = np.float32(img)

    tf = transform.Compose([
        transform.Resize((cfg.img_h, cfg.img_w)),
        transform.ToTensor(),
        transform.Normalize(mean=mean, std=std)
    ])

    img, _ = tf(img, np.zeros((h, w), dtype=np.uint8))
    img = img.unsqueeze(0).to(device)

    with torch.no_grad():
        pred = model(img)[0][0]

    pred = pred.squeeze().cpu().numpy()
    pred = (pred - pred.min()) / (pred.max() - pred.min() + 1e-8)
    pred = (pred * 255).astype(np.uint8)
    pred = cv2.resize(pred, (w, h))

    os.makedirs('demo_output', exist_ok=True)
    out_path = 'demo_output/output.png'
    cv2.imwrite(out_path, pred)

    print(f"✅ Output saved at: {out_path}")

if __name__ == '__main__':
    main()
