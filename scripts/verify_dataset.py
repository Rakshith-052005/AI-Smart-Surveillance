import os
import glob
from collections import defaultdict

def verify_yolo_dataset(dataset_yaml_path):
    import yaml
    with open(dataset_yaml_path, 'r') as f:
        data = yaml.safe_load(f)
    
    base_path = data.get('path', os.path.dirname(dataset_yaml_path))
    classes = data.get('names', {})
    print(f"Dataset Base Path: {base_path}")
    print(f"Classes: {classes}")

    splits = ['train', 'val', 'test']
    
    total_images = 0
    total_labels = 0
    missing_labels = 0
    missing_images = 0
    empty_labels = 0
    invalid_boxes = 0
    class_distribution = defaultdict(int)

    for split in splits:
        if split not in data:
            continue
        
        # Resolve paths
        image_dir = os.path.join(base_path, data[split])
        # Assume labels are in labels/split relative to base_path, based on standard YOLO format
        # If images are in images/split, labels are in labels/split
        label_dir = image_dir.replace('images', 'labels')
        
        if not os.path.exists(image_dir):
            print(f"Directory missing: {image_dir}")
            continue

        images = glob.glob(os.path.join(image_dir, '*.*'))
        
        split_images = len(images)
        split_labels = 0
        total_images += split_images
        print(f"\n--- Checking split: {split} ({split_images} images) ---")

        for img_path in images:
            basename = os.path.splitext(os.path.basename(img_path))[0]
            label_path = os.path.join(label_dir, f"{basename}.txt")
            
            if not os.path.exists(label_path):
                missing_labels += 1
                continue
                
            split_labels += 1
            total_labels += 1
            
            with open(label_path, 'r') as lf:
                lines = lf.readlines()
                if len(lines) == 0:
                    empty_labels += 1
                
                for line in lines:
                    parts = line.strip().split()
                    if len(parts) != 5:
                        invalid_boxes += 1
                        continue
                    cls_id, x, y, w, h = parts
                    try:
                        cls_id = int(cls_id)
                        x, y, w, h = map(float, (x, y, w, h))
                        if not (0 <= x <= 1 and 0 <= y <= 1 and 0 <= w <= 1 and 0 <= h <= 1):
                            invalid_boxes += 1
                        class_distribution[cls_id] += 1
                    except ValueError:
                        invalid_boxes += 1

        print(f"Images: {split_images}, Labels found: {split_labels}")

    print("\n================ Verification Summary ================")
    print(f"Total Images: {total_images}")
    print(f"Total Labels: {total_labels}")
    print(f"Missing Labels: {missing_labels}")
    print(f"Empty Label Files: {empty_labels}")
    print(f"Invalid Bounding Boxes: {invalid_boxes}")
    
    print("\nClass Distribution:")
    for cls_id, count in class_distribution.items():
        name = classes.get(cls_id, f"Unknown ({cls_id})")
        print(f" - {name}: {count}")

    if total_images == 0:
        print("\nWARNING: No images found! You need to download the dataset.")
        print("Please fetch the YouTube-GDD dataset and extract into datasets/youtube_gdd/")

if __name__ == '__main__':
    yaml_path = os.path.join(os.path.dirname(__file__), '..', 'configs', 'dataset.yaml')
    verify_yolo_dataset(os.path.abspath(yaml_path))
