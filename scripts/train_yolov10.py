import os
from ultralytics import YOLO

def train_model():
    # Model configuration
    model_name = 'yolov10n.pt'  # Using the nano version for GTX 1650 4GB
    
    # Path to dataset configuration
    dataset_yaml = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'configs', 'dataset.yaml'))
    
    if not os.path.exists(dataset_yaml):
        print(f"Error: Dataset configuration not found at {dataset_yaml}")
        return

    print("Initializing YOLOv10-N model...")
    # Initialize model
    model = YOLO(model_name)
    
    # GTX 1650 4GB Optimized Training Configuration
    # - batch=8 or 4 to prevent CUDA Out Of Memory
    # - imgsz=416 or 640 (smaller is safer for 4GB VRAM)
    # - amp=True for Automatic Mixed Precision (saves VRAM)
    # - cache=False to save RAM (if RAM is also limited)
    
    print("Starting training (Lightweight Configuration for GTX 1650 4GB)...")
    results = model.train(
        data=dataset_yaml,
        epochs=100,           # Adjust based on needs
        imgsz=416,            # Reduced image size to fit in 4GB VRAM
        batch=8,              # Small batch size to avoid OOM
        device=0,             # Use GPU 0
        amp=True,             # Automatic Mixed Precision
        workers=2,            # Reduced data loader workers
        project=os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'training')),
        name='yolov10n_youtube_gdd',
        exist_ok=True,
        # Optimizer and hyperparams can be tweaked here
        optimizer='auto',
        lr0=0.01
    )
    print("Training configuration completed.")

if __name__ == '__main__':
    # DO NOT start full training as per user instructions
    # We are just validating that the script is ready
    print("YOLOv10-N Training Script Configured.")
    print("Run this script to start training once the dataset is fully prepared.")
    # train_model() # Uncomment to start training
