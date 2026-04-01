"""
STEP 1 TEST: Pose extraction using YOLOv8
Run: py -3.12 test_pose.py --video sample_videos/v_WallPushups_g22_c04.avi

First time running: YOLOv8 will auto-download the pose model (~6MB). 
Just let it download - only happens once.
"""

import cv2
import numpy as np
import argparse
import sys
from ultralytics import YOLO

# YOLOv8 keypoint indices (17 COCO keypoints)
# 0:nose, 1:left_eye, 2:right_eye, 3:left_ear, 4:right_ear
# 5:left_shoulder, 6:right_shoulder, 7:left_elbow, 8:right_elbow
# 9:left_wrist, 10:right_wrist, 11:left_hip, 12:right_hip
# 13:left_knee, 14:right_knee, 15:left_ankle, 16:right_ankle

def get_joint_angle(a, b, c):
    """
    Angle at joint B formed by A-B-C. Returns degrees.
    """
    a, b, c = np.array(a), np.array(b), np.array(c)
    ba = a - b
    bc = c - b
    cosine = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-6)
    return round(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))), 2)


def extract_key_angles(keypoints):
    """
    keypoints: numpy array of shape (17, 2) — x,y for each joint.
    Returns dict of angle_name -> degrees.
    """
    def pt(idx):
        return keypoints[idx][:2]  # x, y only

    # Check visibility — skip if keypoint is at (0,0)
    def visible(idx):
        return not (keypoints[idx][0] < 1 and keypoints[idx][1] < 1)

    angles = {}

    # Left knee: left_hip(11) - left_knee(13) - left_ankle(15)
    if visible(11) and visible(13) and visible(15):
        angles["left_knee"] = get_joint_angle(pt(11), pt(13), pt(15))

    # Right knee: right_hip(12) - right_knee(14) - right_ankle(16)
    if visible(12) and visible(14) and visible(16):
        angles["right_knee"] = get_joint_angle(pt(12), pt(14), pt(16))

    # Left hip: left_shoulder(5) - left_hip(11) - left_knee(13)
    if visible(5) and visible(11) and visible(13):
        angles["left_hip"] = get_joint_angle(pt(5), pt(11), pt(13))

    # Right hip: right_shoulder(6) - right_hip(12) - right_knee(14)
    if visible(6) and visible(12) and visible(14):
        angles["right_hip"] = get_joint_angle(pt(6), pt(12), pt(14))

    # Left elbow: left_shoulder(5) - left_elbow(7) - left_wrist(9)
    if visible(5) and visible(7) and visible(9):
        angles["left_elbow"] = get_joint_angle(pt(5), pt(7), pt(9))

    # Right elbow: right_shoulder(6) - right_elbow(8) - right_wrist(10)
    if visible(6) and visible(8) and visible(10):
        angles["right_elbow"] = get_joint_angle(pt(6), pt(8), pt(10))

    # Left shoulder: left_elbow(7) - left_shoulder(5) - left_hip(11)
    if visible(7) and visible(5) and visible(11):
        angles["left_shoulder"] = get_joint_angle(pt(7), pt(5), pt(11))

    # Right shoulder: right_elbow(8) - right_shoulder(6) - right_hip(12)
    if visible(8) and visible(6) and visible(12):
        angles["right_shoulder"] = get_joint_angle(pt(8), pt(6), pt(12))

    # Spine proxy: left_shoulder(5) - left_hip(11) - right_hip(12)
    if visible(5) and visible(11) and visible(12):
        angles["spine"] = get_joint_angle(pt(5), pt(11), pt(12))

    return angles


def draw_angles_on_frame(frame, angles):
    y = 30
    for name, val in angles.items():
        color = (0, 255, 0) if 80 < val < 170 else (0, 0, 255)
        cv2.putText(frame, f"{name}: {val:.1f}deg",
                    (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        y += 20
    return frame


def process_video(source):
    print("\nLoading YOLOv8 pose model...")
    model = YOLO("yolov8n-pose.pt")  # auto-downloads ~6MB on first run
    print("Model loaded!\n")

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"ERROR: Could not open: {source}")
        sys.exit(1)

    frame_count = 0
    all_angles = []

    print("="*50)
    print("Processing... Press Q to stop.")
    print("="*50 + "\n")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1

        # Run YOLOv8 pose on frame
        results = model(frame, verbose=False)

        pose_detected = False
        for result in results:
            if result.keypoints is not None and len(result.keypoints.xy) > 0:
                # Take the first detected person
                kps = result.keypoints.xy[0].cpu().numpy()  # shape (17, 2)

                if kps.shape[0] == 17:
                    pose_detected = True

                    # Draw skeleton using YOLO's built-in renderer
                    annotated = result.plot()

                    # Extract and overlay angles
                    angles = extract_key_angles(kps)
                    if angles:
                        all_angles.append(angles)
                        annotated = draw_angles_on_frame(annotated, angles)

                    if frame_count % 30 == 0:
                        print(f"Frame {frame_count}: {angles}")

                    cv2.imshow("Pose Test - Press Q to quit", annotated)
                    break

        if not pose_detected:
            cv2.putText(frame, "No pose detected", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            cv2.imshow("Pose Test - Press Q to quit", frame)

        if cv2.waitKey(10) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

    if all_angles:
        print("\n" + "="*50)
        print(f"Processed {frame_count} frames, pose detected in {len(all_angles)}")
        print("\nAverage angles across video:")
        all_keys = all_angles[0].keys()
        for key in all_keys:
            vals = [a[key] for a in all_angles if key in a]
            if vals:
                print(f"  {key:<20}: {np.mean(vals):.1f} deg")
        print("="*50)
        print("\nSUCCESS: Pose extraction working!")
    else:
        print("WARNING: No poses detected.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", type=str, default=None)
    args = parser.parse_args()
    process_video(args.video if args.video else 0)