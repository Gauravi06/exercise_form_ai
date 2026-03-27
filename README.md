# 🏋️ Exercise Form AI

## 📌 Problem

Incorrect exercise form can lead to serious injuries such as joint damage and muscle strain. Most people exercise without expert supervision, making it difficult to detect poor posture and movement patterns early.

---

## 💡 Solution

Exercise Form AI is a machine learning-based system that analyzes exercise videos and detects incorrect form using pose estimation and biomechanical analysis.

---

## ⚙️ Tech Stack

* Python
* OpenCV
* YOLOv8 Pose Estimation
* Scikit-learn (Random Forest)
* NumPy, Pandas
* Streamlit

---

## 🚀 Features

* Upload exercise video
* Detect human pose and keypoints
* Calculate joint angles
* Identify incorrect form (e.g., back sag)
* Display confidence score and analytics

---

## 🔄 Workflow

1. User uploads an exercise video through the Streamlit interface
2. Video frames are extracted and processed
3. YOLOv8 Pose model detects human keypoints (joints)
4. Joint angles are calculated from keypoints
5. Extracted features are passed to a trained Random Forest model
6. Model predicts whether the form is correct or incorrect
7. System displays results with confidence score and joint-level analysis

---

## ▶️ How to Run

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the App

```bash
streamlit run app.py
```

### 3. Open in Browser

http://localhost:8501

---

## 📊 Output

* Pose visualization
* Detected errors
* Confidence score
* Joint angle breakdown

---

## 📁 Project Structure

```
EXERCISE-FORM-AI/
│
├── app.py
├── model/
│   └── exercise_model.pkl
├── yolov8n-pose.pt
├── sample_videos/
├── notebooks/
│   └── training.ipynb
├── requirements.txt
└── README.md
```

---

## 🔮 Future Scope

* Real-time webcam analysis
* More exercise types
* Mobile app integration
* Personalized feedback

---
