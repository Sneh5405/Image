import torch
import torchvision.transforms as T
from torchvision.models import resnet50, ResNet50_Weights
import cv2
import json
from PIL import Image

def main():
    print("🧠 Loading ImageNet Object Classifier (ResNet50)...")
    
    # We will use ResNet50 pre-trained on ImageNet (which knows 1,000 different objects like cars, boats, planes, etc.)
    weights = ResNet50_Weights.DEFAULT
    model = resnet50(weights=weights)
    model.eval()

    # Preprocessing pipeline required for ResNet
    preprocess = weights.transforms()

    # Get the human-readable text labels (e.g. 'speedboat')
    categories = weights.meta["categories"]

    try:
        with open('video_detections/detection_log.json', 'r') as f:
            log_data = json.load(f)
    except FileNotFoundError:
        print("❌ Could not find video_detections/detection_log.json! Run infer_video.py first.")
        return

    print(f"🔍 Analyzing {len(log_data)} detected objects from the log...\n")

    for entry in log_data:
        image_path = entry.get("original_image")
        saliency_path = entry.get("saliency_image")
        
        if not image_path or not saliency_path:
            continue
            
        # We will do exactly what we discussed: use the Saliency Map to crop out the object perfectly!
        orig_cv = cv2.imread(image_path)
        sal_cv = cv2.imread(saliency_path, cv2.IMREAD_GRAYSCALE)
        
        # Create a clean binary mask (Object = White, Background = Black)
        _, mask = cv2.threshold(sal_cv, 127, 255, cv2.THRESH_BINARY)
        
        # Black out all the background trees/water/roads so the AI doesn't get confused
        masked_cv = cv2.bitwise_and(orig_cv, orig_cv, mask=mask)
        
        # Convert to PIL Image for the PyTorch Classifier
        color_converted = cv2.cvtColor(masked_cv, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(color_converted)
        
        # Find the bounding box so we can crop the image nice and tight around the object
        x, y, w, h = cv2.boundingRect(mask)
        if w > 0 and h > 0:
            img = img.crop((x, y, x+w, y+h))
                
        # Send the perfectly cut-out object directly into ResNet
        batch = preprocess(img).unsqueeze(0)
        
        with torch.no_grad():
            prediction = model(batch).squeeze(0).softmax(0)
            
        # Get the highest probability guess
        class_id = prediction.argmax().item()
        score = prediction[class_id].item()
        category_name = categories[class_id]
        
        # Save it to our database
        entry['classification'] = category_name
        entry['confidence'] = round(score * 100, 1)
        
        print(f"Timestamp {entry['timestamp']}: I think this is a -> {category_name.upper()} ({entry['confidence']}% confident)")

    # Save the new, smarter log
    with open('video_detections/detection_log_classified.json', 'w') as f:
        json.dump(log_data, f, indent=4)
        
    print("\n✅ Classification complete! A new log file `detection_log_classified.json` was created.")

if __name__ == "__main__":
    main()
