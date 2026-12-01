#!/usr/bin/env python3
import os
import sqlite3
from typing import Optional, Tuple
import cv2
import numpy as np
from hailo_platform import FormatType, VDevice
from picamera2 import Picamera2

# Configuration & Paths
BASE_DIR = "/home/chiagekliang/chiagekliangIMP"
DB_PATH = os.path.join(BASE_DIR, "robot_faces.db")
HAILO10_FACE_HEF = os.path.join(BASE_DIR, "arcface_mobilefacenet_hailo10.hef")
YUNET_MODEL_PATH = os.path.join(BASE_DIR, "face_detection_yunet_2023mar.onnx")
DEFAULT_NUM_SAMPLES = 5


def extract_face_crop(
    frame: np.ndarray,
    bbox_xywh: Tuple[float, float, float, float],
    *,
    pad_ratio: float = 0.0,
) -> np.ndarray:
    """Extract a clamped [y1:y2, x1:x2] crop from frame using [x, y, w, h] coordinates."""
    if frame is None or not hasattr(frame, "shape") or len(frame.shape) < 2:
        return np.empty((0, 0, 3), dtype=np.uint8)

    h, w = frame.shape[:2]
    if h <= 0 or w <= 0:
        return np.empty((0, 0, 3), dtype=np.uint8)

    x, y, bw, bh = (
        float(bbox_xywh[0]),
        float(bbox_xywh[1]),
        float(bbox_xywh[2]),
        float(bbox_xywh[3]),
    )
    if bw <= 0.0 or bh <= 0.0:
        return np.empty((0, 0, 3), dtype=np.uint8)

    cx = x + 0.5 * bw
    cy = y + 0.5 * bh
    scale = 1.0 + max(0.0, float(pad_ratio))
    half_w = 0.5 * bw * scale
    half_h = 0.5 * bh * scale

    x1 = max(0, min(int(round(cx - half_w)), w))
    y1 = max(0, min(int(round(cy - half_h)), h))
    x2 = max(0, min(int(round(cx + half_w)), w))
    y2 = max(0, min(int(round(cy + half_h)), h))

    if x2 <= x1 or y2 <= y1:
        return np.empty((0, 0, 3), dtype=np.uint8)

    return frame[y1:y2, x1:x2]


def l2_normalize(vec: np.ndarray) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(arr))
    return arr / norm if norm > 0.0 else arr


class Hailo10FaceEmbedder:
    """Computes L2-normalized face embeddings on Hailo-10H using UINT8 [0..255] input."""

    def __init__(self, hef_path: str):
        if not os.path.exists(hef_path):
            raise FileNotFoundError(f"[ERROR] HEF model missing at {hef_path}")

        params = VDevice.create_params()
        self.target = VDevice(params)
        self.infer_model = self.target.create_infer_model(hef_path)
        self.infer_model.set_batch_size(1)

        self.infer_model.input().set_format_type(FormatType.UINT8)
        self.infer_model.output().set_format_type(FormatType.FLOAT32)

        self.configured_infer_model = self.infer_model.configure()

        in_shape = self.infer_model.input().shape
        self.input_height = int(in_shape[0]) if len(in_shape) >= 2 else 112
        self.input_width = int(in_shape[1]) if len(in_shape) >= 2 else 112
        self.output_shape = self.infer_model.output().shape

    def get_embedding(
        self, face_image: np.ndarray, *, input_is_rgb: bool = False
    ) -> Optional[np.ndarray]:
        if face_image is None or face_image.size == 0:
            return None
        if self.configured_infer_model is None or self.infer_model is None:
            return None

        resized = cv2.resize(
            face_image,
            (self.input_width, self.input_height),
            interpolation=cv2.INTER_LINEAR,
        )
        rgb_frame = (
            resized if input_is_rgb else cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        )
        input_data = np.expand_dims(
            np.ascontiguousarray(rgb_frame, dtype=np.uint8), axis=0
        )

        bindings = self.configured_infer_model.create_bindings()
        output_buffer = np.empty(self.output_shape, dtype=np.float32)

        bindings.input().set_buffer(input_data)
        bindings.output().set_buffer(output_buffer)

        self.configured_infer_model.run([bindings], timeout=10000)

        return l2_normalize(np.squeeze(output_buffer))

    def close(self) -> None:
        self.configured_infer_model = None
        self.infer_model = None
        if getattr(self, "target", None) is not None:
            release_fn = getattr(self.target, "release", None)
            if callable(release_fn):
                release_fn()
            self.target = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


def init_database(db_path: str) -> None:
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            role TEXT NOT NULL,
            embedding BLOB NOT NULL
        )
    """)
    conn.commit()
    conn.close()


def save_embeddings_to_db(
    db_path: str,
    name: str,
    role: str,
    embeddings: list[np.ndarray],
) -> int:
    """Insert each captured embedding as its own row in the users table."""
    if not embeddings:
        return 0

    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    inserted = 0
    try:
        for emb in embeddings:
            emb_bytes = l2_normalize(emb).astype(np.float32).tobytes()
            cursor.execute(
                "INSERT INTO users (name, role, embedding) VALUES (?, ?, ?)",
                (name, role, emb_bytes),
            )
            inserted += 1
        conn.commit()
    finally:
        conn.close()

    print(
        f"\n[SUCCESS] Saved {inserted} individual angle embeddings for {name} ({role}) "
        f"into {db_path}."
    )
    return inserted


def enroll_user(name: str, role: str, num_samples: int = DEFAULT_NUM_SAMPLES) -> None:
    if num_samples < 1:
        raise ValueError("num_samples must be at least 1")

    init_database(DB_PATH)
    embedder = Hailo10FaceEmbedder(HAILO10_FACE_HEF)

    if not os.path.exists(YUNET_MODEL_PATH):
        print(f"[ERROR] YuNet model missing at {YUNET_MODEL_PATH}")
        embedder.close()
        return

    picam2 = Picamera2()
    picam2.configure(
        picam2.create_video_configuration(main={"size": (640, 480), "format": "RGB888"})
    )
    picam2.start()

    face_detector = cv2.FaceDetectorYN.create(
        model=YUNET_MODEL_PATH,
        config="",
        input_size=(640, 480),
        score_threshold=0.85,
        nms_threshold=0.3,
        top_k=5000,
    )

    print(
        f"\n[ENROLLMENT] Capturing {num_samples} individual angle samples for {name}. "
        "Change head angle/distance between captures. "
        "Press [SPACE] to capture, [r] to reset, or [q] to cancel."
    )

    embeddings: list[np.ndarray] = []

    try:
        while len(embeddings) < num_samples:
            frame_raw = picam2.capture_array()
            if frame_raw is None:
                continue

            # Picamera2 "RGB888" is already BGR in memory for OpenCV
            bgr_frame = frame_raw
            h_frame, w_frame = bgr_frame.shape[:2]
            face_detector.setInputSize((w_frame, h_frame))

            _, faces = face_detector.detect(bgr_frame)
            display_frame = bgr_frame.copy()
            current_crop = None

            if faces is not None and len(faces) > 0:
                best_face = max(faces, key=lambda f: f[-1])
                x, y, w, h = map(int, best_face[:4])

                crop_candidate = extract_face_crop(
                    bgr_frame,
                    (best_face[0], best_face[1], best_face[2], best_face[3]),
                    pad_ratio=0.0,
                )
                if crop_candidate.size > 0:
                    current_crop = crop_candidate

                xmin = max(0, min(x, w_frame))
                ymin = max(0, min(y, h_frame))
                xmax = max(0, min(x + w, w_frame))
                ymax = max(0, min(y + h, h_frame))

                cv2.rectangle(display_frame, (xmin, ymin), (xmax, ymax), (0, 255, 0), 2)
                landmarks = best_face[4:14].reshape((5, 2))
                for pt in landmarks:
                    cv2.circle(display_frame, (int(pt[0]), int(pt[1])), 3, (255, 0, 0), -1)

                status = (
                    f"Angle {len(embeddings) + 1}/{num_samples} Ready - "
                    "SPACE: Capture | r: Reset | q: Quit"
                )
                cv2.putText(
                    display_frame,
                    status,
                    (15, 35),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (0, 255, 0),
                    2,
                )
            else:
                status = (
                    f"Captured {len(embeddings)}/{num_samples} - "
                    "No Face Detected | r: Reset | q: Quit"
                )
                cv2.putText(
                    display_frame,
                    status,
                    (15, 35),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (0, 0, 255),
                    2,
                )

            cv2.imshow("Enrollment Preview", display_frame)
            key = cv2.waitKey(1) & 0xFF

            if key == ord(" "):
                if current_crop is not None and current_crop.size > 0:
                    emb = embedder.get_embedding(current_crop, input_is_rgb=False)
                    if emb is not None:
                        embeddings.append(emb)
                        print(
                            f"[INFO] Captured angle sample {len(embeddings)}/{num_samples} "
                            f"for {name}."
                        )
                    else:
                        print("[WARNING] Failed to compute embedding. Try again.")
                else:
                    print("[WARNING] No valid face crop to capture. Try again.")
            elif key == ord("r"):
                embeddings.clear()
                print("[INFO] Cleared captured samples for this session.")
            elif key == ord("q"):
                embeddings.clear()
                break
    finally:
        picam2.stop()
        cv2.destroyAllWindows()
        embedder.close()

    if len(embeddings) == num_samples:
        save_embeddings_to_db(DB_PATH, name, role, embeddings)
    else:
        print(
            f"[ERROR] Enrollment incomplete ({len(embeddings)}/{num_samples} captured) "
            "or canceled."
        )


if __name__ == "__main__":
    user_name = input("Enter Name: ").strip()
    user_role = input("Enter Role (e.g., VIP_FOLLOW): ").strip()
    if not user_name or not user_role:
        print("[ERROR] Name and role are required.")
    else:
        enroll_user(user_name, user_role, num_samples=DEFAULT_NUM_SAMPLES)