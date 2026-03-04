import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'

from roboflow import Roboflow
from ultralytics import YOLO

def main():
    print("Đang tải dữ liệu từ Roboflow về máy...")
    rf = Roboflow(api_key="KufI8JASpPK7CXB78QUd")
    project = rf.workspace("thinhne-tbbus").project("traffic_kaggle-u7fyo")
    version = project.version(1)
    dataset = version.download("yolov8")
    
    print(f"✅ Đã tải xong! Dữ liệu nằm ở: {dataset.location}")

    print("Đang tải model YOLO11 gốc làm nền tảng...")
    model = YOLO('yolo11n.pt')

    print("🚀 BẮT ĐẦU TRAINING...")
    results = model.train(
        data=f"{dataset.location}/data.yaml", 
        epochs=20,          
        imgsz=640,          
        batch=8,       
        plots=True,
        device='' 
    )
    
    print("File mô hình nằm trong thư mục: runs/detect/train/weights/best.pt")


if __name__ == '__main__':
    main()