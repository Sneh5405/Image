import sys, os
sys.path.append(os.path.abspath("."))
import argparse
import cv2
import torch
import numpy as np
import json
from datetime import timedelta

from HFCNet.model.model import HFCNet
from HFCNet.util import transform, config

def format_timedelta(sec):
    # Formats seconds into HH:MM:SS
    return str(timedelta(seconds=int(sec)))

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, required=True, help='Path to model weights')
    parser.add_argument('--video', type=str, required=True, help='Path to input video (.mp4)')
    parser.add_argument('--threshold', type=float, default=0.5, help='Saliency threshold (0.0 to 1.0) to filter background noise')
    parser.add_argument('--min_area', type=int, default=500, help='Minimum number of salient pixels required to trigger a save')
    parser.add_argument('--skip_frames', type=int, default=15, help='Process every N frames to speed up execution')
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    cfg = config.load_cfg_from_cfg_file('HFCNet/config/dataset_o.yaml')

    print("Loading AI Model into memory...")
    model = HFCNet(cfg)
    checkpoint = torch.load(args.model, map_location='cpu')
    model.load_state_dict(checkpoint['model'])
    model.to(device)
    model.eval()

    value_scale = 255
    mean = [0.485 * value_scale, 0.456 * value_scale, 0.406 * value_scale]
    std = [0.229 * value_scale, 0.224 * value_scale, 0.225 * value_scale]

    tf = transform.Compose([
        transform.Resize((cfg.img_h, cfg.img_w)),
        transform.ToTensor(),
        transform.Normalize(mean=mean, std=std)
    ])

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        print(f"❌ Error opening video {args.video}")
        return

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps == 0: fps = 30.0

    os.makedirs('video_detections', exist_ok=True)
    detected_log = []
    
    frame_count = 0
    print(f"🎬 Processing video at {fps} frames per second...")
    print(f"Analyzing every {args.skip_frames}th frame to save time.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        # Optimization: Only process every N frames so we don't calculate everything
        if frame_count % args.skip_frames != 0:
            frame_count += 1
            continue

        h, w = frame.shape[:2]
        img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = np.float32(img)

        # Run model
        img_tensor, _ = tf(img, np.zeros((h, w), dtype=np.uint8))
        img_tensor = img_tensor.unsqueeze(0).to(device)

        with torch.no_grad():
            pred = model(img_tensor)[0][0]

        pred = pred.squeeze().cpu().numpy()
        pred = (pred - pred.min()) / (pred.max() - pred.min() + 1e-8)
        
        # Check for Objects!
        # Create a mask where only pixels > threshold are kept
        salient_mask = (pred > args.threshold).astype(np.uint8)
        pixel_count = np.sum(salient_mask)

        # Calculate time
        timestamp_sec = frame_count / fps
        formatted_time = format_timedelta(timestamp_sec)
        
        # If the object is big enough, log it and save the picture
        if pixel_count > args.min_area:
            safe_time = formatted_time.replace(':', '-')
            
            # Save original frame where object was found
            frame_filename = f'video_detections/detected_{safe_time}.png'
            cv2.imwrite(frame_filename, frame)
            
            # Save the black & white saliency map too
            saliency_filename = f'video_detections/saliency_{safe_time}.png'
            pred_img = (pred * 255).astype(np.uint8)
            pred_img = cv2.resize(pred_img, (w, h))
            cv2.imwrite(saliency_filename, pred_img)
            
            print(f"🚨 Object detected at {formatted_time}! (Size: {pixel_count} pixels) -> Saved both images.")
            
            detected_log.append({
                "timestamp": formatted_time,
                "seconds": round(timestamp_sec, 2),
                "salient_size": int(pixel_count),
                "original_image": frame_filename,
                "saliency_image": saliency_filename
            })

        frame_count += 1

    # Save the log to a JSON database file
    with open('video_detections/detection_log.json', 'w') as f:
        json.dump(detected_log, f, indent=4)
        
    print(f"\n✅ Video completely processed!")
    print(f"Found objects at {len(detected_log)} different timestamps.")
    print("Check the 'video_detections' folder for your images and log file.")

if __name__ == "__main__":
    main()
