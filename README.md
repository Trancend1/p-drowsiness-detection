# 💤 Drowsiness Detection with YOLOv11

This is a **personal deep learning project** for self-learning, focusing on detecting driver drowsiness using **YOLOv11** object detection model.  
The system is trained to classify facial states into three categories:

- 😐 **Awake**  
- 😴 **Drowsy**  
- 😮 **Yawn**

---

## 📂 Datasets

This project uses two types of datasets:

1. **Roboflow Dataset**  
   - Publicly available dataset prepared via [Roboflow](https://roboflow.com).  
   - Contains labeled images related to facial states for drowsiness detection.  

2. **Custom Labeled Dataset**  
   - Built from scratch using manually collected images.  
   - Labeled with **3 categories**: `awake`, `drowsy`, `yawn`.  
   - Annotation tool: [LabelImg](https://github.com/heartexlabs/labelImg).

---

## 🧠 Model

- Base model: **YOLOv11** (state-of-the-art object detection).  
- Trained for multi-class classification of facial states.  
- Training pipeline:
  - Data preprocessing and augmentation.
  - Model training with both Roboflow dataset and custom dataset.
  - Evaluation on validation/test sets.

---

## ⚙️ Requirements

Before running, set up a Python environment:
pip install -r requirements.txt

Main dependencies:
Python 3.9+
PyTorch
OpenCV
Ultralytics YOLO (YOLOv11)

📊 Labels

The model detects and classifies into the following classes:
awake
drowsy
yawn

🎯 Goals

Build an end-to-end drowsiness detection system.
Learn the full pipeline of dataset preparation, labeling, training, and inference.
Improve understanding of deep learning with YOLO models.

📌 Notes

This project is for self-learning only and not intended for production use.
Future improvements:
Larger dataset collection.
Model fine-tuning and optimization.
Integration with alert/notification systems for real-world use.
