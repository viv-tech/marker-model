from ultralytics import YOLO

def main():
    # 1. Load a pre-trained model (recommended for transfer learning)
    # 'yolov8n.pt' is the "Nano" version: fastest and smallest. 
    # If accuracy is low, try 'yolov8s.pt' (Small) or 'yolov8m.pt' (Medium).
    model = YOLO('yolov8n.pt')

    # 2. Train the model
    results = model.train(
        data='data.yaml', # Path to your config file
        epochs=50,                          # 50 loops over the data is usually enough for simple shapes
        imgsz=640,                          # Image size
        batch=16,                           # How many images to process at once
        name='superbill_mark_detector'      # Name of this training run
    )

if __name__ == '__main__':
    main()