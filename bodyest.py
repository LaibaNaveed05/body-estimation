import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import time

# ─────────────────────────────────────────────
# CONSTANTS: Pose connections (MediaPipe standard)
# ─────────────────────────────────────────────
POSE_CONNECTIONS = [
    # Upper body
    (11, 12), (11, 23), (12, 24), (23, 24),  # Shoulders-hips
    (11, 13), (13, 15),                      # Left upper arm, elbow
    (12, 14), (14, 16),                      # Right upper arm, elbow
    (15, 17), (17, 19), (19, 21),            # Left forearm, wrist, pinky
    (16, 18), (18, 20), (20, 22),            # Right forearm, wrist, pinky
    
    # Lower body
    (23, 25), (25, 27), (27, 29), (29, 31),  # Left leg: hip-knee-ankle-heel
    (24, 26), (26, 28), (28, 30), (30, 32),  # Right leg
    
    # Head/neck
    (0, 1), (1, 2), (0, 2),                  # Nose-eyes
    (0, 11), (0, 12),                        # Nose-shoulders
]

# Landmark indices for angles (MediaPipe PoseLandmark)
LM = {
    'NOSE': 0,
    'LEFT_EYE_INNER': 1, 'LEFT_EYE': 2, 'LEFT_EYE_OUTER': 3,
    'RIGHT_EYE_INNER': 4, 'RIGHT_EYE': 5, 'RIGHT_EYE_OUTER': 6,
    'LEFT_EAR': 7, 'RIGHT_EAR': 8,
    'MOUTH_LEFT': 9, 'MOUTH_RIGHT': 10,
    'LEFT_SHOULDER': 11, 'RIGHT_SHOULDER': 12,
    'LEFT_ELBOW': 13, 'RIGHT_ELBOW': 14,
    'LEFT_WRIST': 15, 'RIGHT_WRIST': 16,
    'LEFT_PINKY': 17, 'RIGHT_PINKY': 18,
    'LEFT_INDEX': 19, 'RIGHT_INDEX': 20,
    'LEFT_THUMB': 21, 'RIGHT_THUMB': 22,
    'LEFT_HIP': 23, 'RIGHT_HIP': 24,
    'LEFT_KNEE': 25, 'RIGHT_KNEE': 26,
    'LEFT_ANKLE': 27, 'RIGHT_ANKLE': 28,
    'LEFT_HEEL': 29, 'RIGHT_HEEL': 30,
    'LEFT_FOOT_INDEX': 31, 'RIGHT_FOOT_INDEX': 32,
}

# ─────────────────────────────────────────────
#  HELPER: Calculate angle between 3 points
# ─────────────────────────────────────────────
def calculate_angle(a, b, c):
    a = np.array(a)
    b = np.array(b)
    c = np.array(c)
    radians = np.arctan2(c[1] - b[1], c[0] - b[0]) - np.arctan2(a[1] - b[1], a[0] - b[0])
    angle = np.abs(np.degrees(radians))
    if angle > 180.0:
        angle = 360 - angle
    return round(angle, 1)

# ─────────────────────────────────────────────
#  MAIN CLASS: FullBodyPoseEstimator (New Tasks API)
# ─────────────────────────────────────────────
class FullBodyPoseEstimator:
    def __init__(self, model_path='pose_landmarker_lite.task'):
        BaseOptions = python.BaseOptions
        PoseLandmarker = vision.PoseLandmarker
        PoseLandmarkerOptions = vision.PoseLandmarkerOptions
        RunningMode = vision.RunningMode

        options = PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=model_path),
            running_mode=RunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=0.5,
            min_pose_presence_confidence=0.5,
            min_tracking_confidence=0.5,
            output_segmentation_masks=False,  # Disable for speed
        )
        self.landmarker = PoseLandmarker.create_from_options(options)
        self.prev_time = 0

    def process(self, frame):
        """Process frame, return results."""
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        timestamp_ms = int(time.time() * 1000)
        results = self.landmarker.detect_for_video(mp_image, timestamp_ms)
        return results, w, h

    def draw_landmarks(self, frame, results, w, h):
        """Draw pose skeleton."""
        if results.pose_landmarks:
            for pose_landmarks in results.pose_landmarks:
                # Draw landmarks
                for lm in pose_landmarks:
                    x, y = int(lm.x * w), int(lm.y * h)
                    cv2.circle(frame, (x, y), 5, (0, 255, 255), -1)
                
                # Draw connections
                for start_idx, end_idx in POSE_CONNECTIONS:
                    if start_idx < len(pose_landmarks) and end_idx < len(pose_landmarks):
                        start = pose_landmarks[start_idx]
                        end = pose_landmarks[end_idx]
                        cv2.line(frame, 
                                 (int(start.x * w), int(start.y * h)),
                                 (int(end.x * w), int(end.y * h)),
                                 (0, 255, 0), 2)
        return frame

    def get_joint_angles(self, results, w, h):
        """Get joint angles dict."""
        angles = {}
        if results.pose_landmarks:
            landmarks = results.pose_landmarks[0]  # Single pose
            def coords(idx):
                if idx < len(landmarks):
                    lm = landmarks[idx]
                    return int(lm.x * w), int(lm.y * h)
                return 0, 0

            # LEFT
            angles["left_elbow"] = calculate_angle(
                coords(LM['LEFT_SHOULDER']), coords(LM['LEFT_ELBOW']), coords(LM['LEFT_WRIST']))
            angles["left_shoulder"] = calculate_angle(
                coords(LM['LEFT_ELBOW']), coords(LM['LEFT_SHOULDER']), coords(LM['LEFT_HIP']))
            angles["left_hip"] = calculate_angle(
                coords(LM['LEFT_SHOULDER']), coords(LM['LEFT_HIP']), coords(LM['LEFT_KNEE']))
            angles["left_knee"] = calculate_angle(
                coords(LM['LEFT_HIP']), coords(LM['LEFT_KNEE']), coords(LM['LEFT_ANKLE']))

            # RIGHT
            angles["right_elbow"] = calculate_angle(
                coords(LM['RIGHT_SHOULDER']), coords(LM['RIGHT_ELBOW']), coords(LM['RIGHT_WRIST']))
            angles["right_shoulder"] = calculate_angle(
                coords(LM['RIGHT_ELBOW']), coords(LM['RIGHT_SHOULDER']), coords(LM['RIGHT_HIP']))
            angles["right_hip"] = calculate_angle(
                coords(LM['RIGHT_SHOULDER']), coords(LM['RIGHT_HIP']), coords(LM['RIGHT_KNEE']))
            angles["right_knee"] = calculate_angle(
                coords(LM['RIGHT_HIP']), coords(LM['RIGHT_KNEE']), coords(LM['RIGHT_ANKLE']))
        return angles

    def draw_angles(self, frame, results, angles, w, h):
        """Overlay angles on frame."""
        if results.pose_landmarks and angles:
            landmarks = results.pose_landmarks[0]
            def coords(idx):
                if idx < len(landmarks):
                    lm = landmarks[idx]
                    return int(lm.x * w), int(lm.y * h)
                return 0, 0

            joint_pos = {
                "left_elbow": coords(LM['LEFT_ELBOW']),
                "left_shoulder": coords(LM['LEFT_SHOULDER']),
                "left_hip": coords(LM['LEFT_HIP']),
                "left_knee": coords(LM['LEFT_KNEE']),
                "right_elbow": coords(LM['RIGHT_ELBOW']),
                "right_shoulder": coords(LM['RIGHT_SHOULDER']),
                "right_hip": coords(LM['RIGHT_HIP']),
                "right_knee": coords(LM['RIGHT_KNEE']),
            }
            for joint, angle in angles.items():
                pos = joint_pos.get(joint)
                if pos[0] > 0:
                    cv2.putText(frame, f"{angle}°", (pos[0] - 30, pos[1] - 20),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        return frame

    def get_fps(self):
        curr_time = time.time()
        fps = 1 / (curr_time - self.prev_time) if self.prev_time > 0 else 0
        self.prev_time = curr_time
        return int(fps)

# ─────────────────────────────────────────────
#  MAIN: Webcam demo
# ─────────────────────────────────────────────
def main():
    cap = cv2.VideoCapture(0)
    estimator = FullBodyPoseEstimator('pose_landmarker_lite.task')

    print("Full Body Pose Estimation (New API) running...")
    print("Press Q to quit.")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)

        # Process
        results, w, h = estimator.process(frame)
        frame = estimator.draw_landmarks(frame, results, w, h)
        angles = estimator.get_joint_angles(results, w, h)
        frame = estimator.draw_angles(frame, results, angles, w, h)

        # FPS & Title
        fps = estimator.get_fps()
        cv2.putText(frame, "Tele-Rehab | Full Body Pose", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 100), 2)
        cv2.putText(frame, f"FPS: {fps}", (10, 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        # Console angles
        if angles:
            angle_str = " | ".join([f"{k.replace('_',' ').title()}: {v}°" for k, v in angles.items()])
            print(f"\r{angle_str}", end="", flush=True)

        cv2.imshow("Full Body Pose Estimation", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("\nSession ended.")

if __name__ == "__main__":
    main()

