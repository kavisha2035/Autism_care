"""
data_pipeline/video_processor.py

Extracts behavioral features from video files using:
  - MediaPipe Face Mesh  → gaze direction, eye contact estimation
  - MediaPipe Hands      → gesture detection
  - MediaPipe Pose       → body orientation, postural features

Output: a 30-dim feature vector per video clip saved to data/features/
"""

import cv2
import numpy as np
from pathlib import Path
from typing import Optional
from loguru import logger

try:
    import mediapipe as mp
    MEDIAPIPE_AVAILABLE = True
except ImportError:
    MEDIAPIPE_AVAILABLE = False
    logger.warning("MediaPipe not installed. Using fallback random feature extraction.")

from src.utils.helpers import load_config


# ─────────────────────────────────────────────────────────────
# MEDIAPIPE SETUP
# ─────────────────────────────────────────────────────────────

class VideoFeatureExtractor:
    """
    Extracts gaze, gesture, and pose features from video frames.
    Falls back to synthetic features if MediaPipe unavailable.
    """

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.vcfg = cfg["video"]
        self.target_fps = self.vcfg["target_fps"]
        self.max_frames = self.vcfg["max_frames"]
        self.frame_size = tuple(self.vcfg["frame_size"])

        if MEDIAPIPE_AVAILABLE:
            self.mp_face_mesh = mp.solutions.face_mesh
            self.mp_hands     = mp.solutions.hands
            self.mp_pose      = mp.solutions.pose

            self.face_mesh = self.mp_face_mesh.FaceMesh(
                max_num_faces=1,
                refine_landmarks=True,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5
            )
            self.hands = self.mp_hands.Hands(
                max_num_hands=2,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5
            )
            self.pose = self.mp_pose.Pose(
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5
            )
            logger.info("MediaPipe initialized successfully.")
        else:
            logger.warning("Running without MediaPipe — features will be zeros.")

    # ─────────────────────────────────────────────────────────
    # FRAME-LEVEL EXTRACTION
    # ─────────────────────────────────────────────────────────

    def _extract_gaze_features(self, frame_rgb: np.ndarray) -> np.ndarray:
        """Extract 12 gaze features from a single frame."""
        if not MEDIAPIPE_AVAILABLE:
            return np.zeros(12, dtype=np.float32)

        h, w = frame_rgb.shape[:2]
        results = self.face_mesh.process(frame_rgb)

        if not results.multi_face_landmarks:
            return np.zeros(12, dtype=np.float32)

        lm = results.multi_face_landmarks[0].landmark

        # Key landmark indices (MediaPipe Face Mesh)
        LEFT_EYE_INNER  = 133
        LEFT_EYE_OUTER  = 33
        RIGHT_EYE_INNER = 362
        RIGHT_EYE_OUTER = 263
        NOSE_TIP        = 4
        LEFT_IRIS_CENTER  = 468
        RIGHT_IRIS_CENTER = 473

        def lm_xy(idx):
            return np.array([lm[idx].x, lm[idx].y])

        # Iris position relative to eye corners (gaze direction proxy)
        try:
            left_iris  = lm_xy(LEFT_IRIS_CENTER)
            right_iris = lm_xy(RIGHT_IRIS_CENTER)
        except IndexError:
            left_iris  = lm_xy(LEFT_EYE_INNER)
            right_iris = lm_xy(RIGHT_EYE_INNER)

        left_eye_center  = (lm_xy(LEFT_EYE_INNER)  + lm_xy(LEFT_EYE_OUTER))  / 2
        right_eye_center = (lm_xy(RIGHT_EYE_INNER) + lm_xy(RIGHT_EYE_OUTER)) / 2

        gaze_x_left  = left_iris[0]  - left_eye_center[0]
        gaze_y_left  = left_iris[1]  - left_eye_center[1]
        gaze_x_right = right_iris[0] - right_eye_center[0]
        gaze_y_right = right_iris[1] - right_eye_center[1]

        # Eye openness (proxy for blink and attention)
        left_openness  = abs(lm[159].y - lm[145].y)
        right_openness = abs(lm[386].y - lm[374].y)

        # Head pose proxy (nose tip displacement from center)
        nose   = lm_xy(NOSE_TIP)
        center = np.array([0.5, 0.5])
        head_x = nose[0] - center[0]
        head_y = nose[1] - center[1]
        head_dist = float(np.linalg.norm(nose - center))

        # Face center y (is child looking up/down?)
        face_y = np.mean([lm[i].y for i in [1, 152, 33, 263]])

        features = np.array([
            gaze_x_left, gaze_y_left,
            gaze_x_right, gaze_y_right,
            left_openness, right_openness,
            head_x, head_y, head_dist,
            face_y,
            abs(gaze_x_left - gaze_x_right),   # gaze divergence
            abs(gaze_y_left - gaze_y_right),
        ], dtype=np.float32)

        return np.clip(features, -1.0, 1.0)

    def _extract_gesture_features(self, frame_rgb: np.ndarray) -> np.ndarray:
        """Extract 10 gesture features from a single frame."""
        if not MEDIAPIPE_AVAILABLE:
            return np.zeros(10, dtype=np.float32)

        results = self.hands.process(frame_rgb)

        if not results.multi_hand_landmarks:
            # No hands detected → zeros with "no hands" flag
            return np.array([0]*9 + [1.0], dtype=np.float32)

        # Use first detected hand
        hand_lm = results.multi_hand_landmarks[0].landmark
        pts = np.array([[l.x, l.y, l.z] for l in hand_lm])

        # Finger extension (tip vs pip y-distance for each finger)
        finger_tips = [4, 8, 12, 16, 20]
        finger_pips = [3, 6, 10, 14, 18]
        extensions = []
        for tip, pip in zip(finger_tips, finger_pips):
            extensions.append(abs(pts[tip][1] - pts[pip][1]))

        # Hand spread (max pairwise distance between fingertips)
        tips_xy = pts[finger_tips, :2]
        spread  = float(np.max(np.linalg.norm(tips_xy[:, None] - tips_xy[None, :], axis=-1)))

        # Pointing index (index tip vs middle tip separation)
        pointing = float(np.linalg.norm(pts[8, :2] - pts[12, :2]))

        # Wrist position (normalized)
        wrist_y = float(pts[0, 1])

        # Hand detected flag
        hand_detected = 0.0

        features = np.array(
            extensions[:5] + [spread, pointing, wrist_y, float(len(results.multi_hand_landmarks) > 1), hand_detected],
            dtype=np.float32
        )
        return np.clip(features, 0.0, 1.0)

    def _extract_pose_features(self, frame_rgb: np.ndarray) -> np.ndarray:
        """Extract 8 pose features from a single frame."""
        if not MEDIAPIPE_AVAILABLE:
            return np.zeros(8, dtype=np.float32)

        results = self.pose.process(frame_rgb)

        if not results.pose_landmarks:
            return np.zeros(8, dtype=np.float32)

        lm = results.pose_landmarks.landmark

        # Key body landmarks
        NOSE       = 0
        L_SHOULDER = 11
        R_SHOULDER = 12
        L_HIP      = 23
        R_HIP      = 24
        L_WRIST    = 15
        R_WRIST    = 16

        def pt(idx):
            return np.array([lm[idx].x, lm[idx].y])

        shoulder_mid = (pt(L_SHOULDER) + pt(R_SHOULDER)) / 2
        hip_mid      = (pt(L_HIP) + pt(R_HIP)) / 2
        nose_pt      = pt(NOSE)

        # Torso tilt
        torso_vec = shoulder_mid - hip_mid
        torso_angle = float(np.arctan2(torso_vec[0], torso_vec[1]))

        # Shoulder width (body size normalization)
        shoulder_width = float(np.linalg.norm(pt(L_SHOULDER) - pt(R_SHOULDER)))

        # Wrist heights relative to shoulders
        l_wrist_rel = float(pt(L_WRIST)[1] - pt(L_SHOULDER)[1])
        r_wrist_rel = float(pt(R_WRIST)[1] - pt(R_SHOULDER)[1])

        # Body center displacement from frame center
        body_center = (shoulder_mid + hip_mid) / 2
        center_dist = float(np.linalg.norm(body_center - np.array([0.5, 0.5])))

        # Head-to-body ratio
        head_body = float(np.linalg.norm(nose_pt - shoulder_mid))

        features = np.array([
            torso_angle,
            shoulder_width,
            l_wrist_rel, r_wrist_rel,
            center_dist,
            head_body,
            float(body_center[0]),  # horizontal position
            float(body_center[1]),  # vertical position
        ], dtype=np.float32)

        return np.clip(features + 0.5, 0.0, 1.0)

    # ─────────────────────────────────────────────────────────
    # VIDEO-LEVEL EXTRACTION
    # ─────────────────────────────────────────────────────────

    def extract_from_video(self, video_path: str) -> Optional[np.ndarray]:
        """
        Process a video file and return a (max_frames, 30) feature array.
        Returns None if the video cannot be opened.
        """
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            logger.error(f"Cannot open video: {video_path}")
            return None

        original_fps = cap.get(cv2.CAP_PROP_FPS) or self.vcfg["input_fps"]
        frame_skip   = max(1, int(original_fps / self.target_fps))

        all_features = []
        frame_idx = 0

        while len(all_features) < self.max_frames:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_idx % frame_skip != 0:
                frame_idx += 1
                continue

            # Preprocess
            frame = cv2.resize(frame, self.frame_size)
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            gaze    = self._extract_gaze_features(frame_rgb)
            gesture = self._extract_gesture_features(frame_rgb)
            pose    = self._extract_pose_features(frame_rgb)

            frame_features = np.concatenate([gaze, gesture, pose])  # (30,)
            all_features.append(frame_features)
            frame_idx += 1

        cap.release()

        if len(all_features) == 0:
            logger.warning(f"No frames extracted from {video_path}")
            return None

        # Pad or truncate to max_frames
        features_arr = np.array(all_features, dtype=np.float32)
        if len(features_arr) < self.max_frames:
            pad = np.zeros((self.max_frames - len(features_arr), 30), dtype=np.float32)
            features_arr = np.vstack([features_arr, pad])
        else:
            features_arr = features_arr[:self.max_frames]

        logger.info(f"Extracted features from {video_path}: shape={features_arr.shape}")
        return features_arr

    def summarize_video_features(self, frame_features: np.ndarray) -> np.ndarray:
        """
        Aggregate per-frame (T, 30) features into a (30,) summary vector
        using mean + std statistics.
        Returns a (60,) vector: [mean_features | std_features]
        """
        mean_f = frame_features.mean(axis=0)
        std_f  = frame_features.std(axis=0)
        return np.concatenate([mean_f, std_f])

    def close(self):
        """Release MediaPipe resources."""
        if MEDIAPIPE_AVAILABLE:
            self.face_mesh.close()
            self.hands.close()
            self.pose.close()


# ─────────────────────────────────────────────────────────────
# BATCH PROCESSING
# ─────────────────────────────────────────────────────────────

def process_video_directory(
    video_dir: str,
    cfg: dict,
    save_dir: str = None
) -> dict:
    """
    Process all .mp4 / .avi videos in video_dir.
    Returns dict: {filename: feature_array}
    """
    extractor = VideoFeatureExtractor(cfg)
    video_dir = Path(video_dir)
    save_dir  = Path(save_dir or cfg["paths"]["data_features"])
    save_dir.mkdir(parents=True, exist_ok=True)

    results = {}
    video_files = list(video_dir.glob("*.mp4")) + list(video_dir.glob("*.avi"))

    if not video_files:
        logger.warning(f"No video files found in {video_dir}")
        return results

    for vf in video_files:
        features = extractor.extract_from_video(str(vf))
        if features is not None:
            out_path = save_dir / f"{vf.stem}_gaze.npy"
            np.save(str(out_path), features)
            results[vf.name] = features
            logger.info(f"Saved → {out_path}")

    extractor.close()
    logger.info(f"Processed {len(results)}/{len(video_files)} videos.")
    return results


# ─────────────────────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    cfg = load_config("config.yaml")
    results = process_video_directory(cfg["paths"]["data_raw"], cfg)
    print(f"\nProcessed {len(results)} videos.")
    for name, feat in results.items():
        print(f"  {name}: shape={feat.shape}")