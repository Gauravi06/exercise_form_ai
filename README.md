# 🏋️ Exercise Form AI

<<<<<<< HEAD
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
=======
An AI-powered system that analyzes exercise form using pose estimation and provides feedback on joint angles and movement.
>>>>>>> cf2eec085a4e262e41031efcca6e72b31c4aa666

---

## 🚀 Features

<<<<<<< HEAD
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
=======
* 📹 Analyze exercise videos
* 🧠 Pose estimation using YOLOv8
* 📊 Joint angle breakdown
* 🏋️ Exercise form evaluation
* 📈 Extendable to multiple exercises

---

## 🧠 How It Works

1. Input video is processed frame by frame
2. Pose estimation model detects key body joints
3. Joint angles are calculated
4. Angles are compared with ideal exercise form
5. Feedback is generated
>>>>>>> cf2eec085a4e262e41031efcca6e72b31c4aa666

---

## 📊 Output

<<<<<<< HEAD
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
=======
* Joint angle breakdown
* Exercise form analysis
* Pose visualization (if enabled)

Example:

* Elbow angle
* Shoulder alignment
* Body posture

---

## 🧪 Model Details

* Pose estimation: YOLOv8 Pose model (`yolov8n-pose.pt`)
* Custom model: `exercise_model.pkl`
* Tracks keypoints and calculates joint angles

---

## 📂 Project Structure

```
exercise-form-ai/
│
├── app/
│   └── app.py
│
├── model/
│   ├── exercise_model.pkl
│   └── yolov8n-pose.pt
│
├── notebooks/
│   └── Exercise_form.ipynb
│
├── sample_videos/
│   └── WallPushups_demo.avi
│
├── utils/
│   └── test_pose.py
│
├── requirements.txt
├── README.md
```

---

## ⚙️ Installation

```bash
git clone https://github.com/Gauravi06/exercise_form_ai.git
cd exercise_form_ai
pip install -r requirements.txt
```

---

## ▶️ Usage

```bash
python app/app.py
>>>>>>> cf2eec085a4e262e41031efcca6e72b31c4aa666
```

---

## 🔮 Future Scope
<<<<<<< HEAD
* Real-time webcam analysis
* More exercise types
* Mobile app integration
* Personalized feedback

---
=======

* Real-time webcam analysis
* More exercise types
* Improved accuracy
* UI integration

---

>>>>>>> cf2eec085a4e262e41031efcca6e72b31c4aa666
