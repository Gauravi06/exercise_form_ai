# 🏋️ Exercise Form AI

An AI-powered system that analyzes exercise form using pose estimation and provides feedback on joint angles and movement.

---

## 🚀 Features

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

---

## 📊 Output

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
```

---

## 🔮 Future Scope

* Real-time webcam analysis
* More exercise types
* Improved accuracy
* UI integration

---

