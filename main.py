from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

from study_focus.drowsiness import DrowsinessDetector, compute_average_ear
from study_focus.focus_inference import FocusPrediction, load_focus_model_bundle


mp_face_mesh = mp.solutions.face_mesh


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Study focus monitor with drowsiness and blank-state detection")
    parser.add_argument("--camera-index", type=int, default=0, help="Webcam index")
    parser.add_argument("--ear-threshold", type=float, default=0.21, help="Lower EAR means more closed eyes")
    parser.add_argument(
        "--alert-duration",
        type=float,
        default=1.2,
        help="Seconds that eyes must stay closed before alerting",
    )
    parser.add_argument("--frame-width", type=int, default=960, help="Capture width")
    parser.add_argument("--frame-height", type=int, default=540, help="Capture height")
    parser.add_argument("--disable-focus-model", action="store_true", help="Disable learned focused/blank classifier")
    parser.add_argument("--focus-run-dir", type=Path, default=None, help="Run directory with config.json and checkpoint")
    parser.add_argument("--focus-checkpoint", type=Path, default=None, help="Specific checkpoint file to load")
    parser.add_argument("--focus-device", type=str, default="auto", help="auto, cpu, cuda, mps")
    parser.add_argument("--focus-update-every", type=int, default=8, help="Run focus inference every N frames")
    parser.add_argument(
        "--blank-threshold",
        type=float,
        default=None,
        help="Optional BLANK probability threshold override. If omitted, the run config value is used.",
    )
    return parser.parse_args()


def draw_status(
    frame,
    metrics,
    eye_points: dict[str, np.ndarray],
    focus_prediction: FocusPrediction | None,
) -> None:
    if metrics.face_detected:
        for points in eye_points.values():
            cv2.polylines(frame, [points], isClosed=True, color=(255, 255, 0), thickness=1)

    if metrics.state == "DROWSY":
        color = (0, 0, 255)
        status_text = "DROWSY"
    elif metrics.state == "AWAKE":
        color = (0, 180, 0)
        status_text = "AWAKE"
    else:
        color = (0, 165, 255)
        status_text = "NO FACE"

    cv2.rectangle(frame, (10, 10), (470, 220), (20, 20, 20), thickness=-1)
    cv2.putText(frame, f"Sleep: {status_text}", (25, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.82, color, 2)
    cv2.putText(
        frame,
        f"EAR: {metrics.ear:.3f}" if metrics.ear is not None else "EAR: N/A",
        (25, 76),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.66,
        (255, 255, 255),
        2,
    )
    cv2.putText(
        frame,
        f"Closed: {metrics.eyes_closed_duration:.2f}s",
        (25, 108),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.66,
        (255, 255, 255),
        2,
    )
    if focus_prediction is None:
        focus_state = "DISABLED"
        focus_color = (130, 130, 130)
        focus_confidence = "Focus confidence: N/A"
    else:
        if focus_prediction.state == "BLANK":
            focus_color = (0, 165, 255)
        elif focus_prediction.state == "FOCUSED":
            focus_color = (0, 180, 0)
        elif focus_prediction.state == "NO_FACE":
            focus_color = (0, 165, 255)
        else:
            focus_color = (255, 255, 0)
        focus_state = focus_prediction.state
        if focus_prediction.blank_probability is not None:
            focus_confidence = f"Blank prob: {focus_prediction.blank_probability:.3f}"
        elif focus_prediction.confidence is not None:
            focus_confidence = f"Focus confidence: {focus_prediction.confidence:.3f}"
        else:
            focus_confidence = (
                f"Focus warmup: {focus_prediction.frames_collected}/{focus_prediction.frames_required}"
            )

    cv2.putText(frame, f"Focus: {focus_state}", (25, 144), cv2.FONT_HERSHEY_SIMPLEX, 0.72, focus_color, 2)
    cv2.putText(
        frame,
        focus_confidence,
        (25, 176),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        (255, 255, 255),
        2,
    )
    cv2.putText(
        frame,
        "Press q to quit",
        (25, 208),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (190, 190, 190),
        1,
    )

    if metrics.state == "DROWSY":
        cv2.rectangle(frame, (0, 0), (frame.shape[1] - 1, frame.shape[0] - 1), color, 8)
    elif focus_prediction is not None and focus_prediction.state == "BLANK":
        cv2.rectangle(frame, (0, 0), (frame.shape[1] - 1, frame.shape[0] - 1), (0, 165, 255), 6)


def main() -> None:
    args = parse_args()
    detector = DrowsinessDetector(
        ear_threshold=args.ear_threshold,
        alert_duration=args.alert_duration,
    )
    focus_bundle = None
    if not args.disable_focus_model:
        try:
            focus_bundle = load_focus_model_bundle(
                run_dir=args.focus_run_dir,
                checkpoint_path=args.focus_checkpoint,
                device_name=args.focus_device,
                update_every=args.focus_update_every,
                blank_threshold=args.blank_threshold,
            )
            print(
                "[info] loaded focus model "
                f"checkpoint={focus_bundle.checkpoint_path} "
                f"device={focus_bundle.device} "
                f"class_names={focus_bundle.class_names}",
                flush=True,
            )
        except FileNotFoundError as error:
            print(f"[info] focus model disabled: {error}", flush=True)

    capture = cv2.VideoCapture(args.camera_index)
    capture.set(cv2.CAP_PROP_FRAME_WIDTH, args.frame_width)
    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, args.frame_height)

    if not capture.isOpened():
        raise RuntimeError("웹캠을 열 수 없습니다. 카메라 연결과 camera-index 값을 확인하세요.")

    try:
        with mp_face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        ) as face_mesh:
            while True:
                ok, frame = capture.read()
                if not ok:
                    raise RuntimeError("웹캠 프레임을 읽지 못했습니다.")

                frame = cv2.flip(frame, 1)
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                results = face_mesh.process(rgb_frame)

                eye_points: dict[str, np.ndarray] = {}
                if results.multi_face_landmarks:
                    face_landmarks = results.multi_face_landmarks[0]
                    ear, eye_points = compute_average_ear(
                        face_landmarks,
                        frame_width=frame.shape[1],
                        frame_height=frame.shape[0],
                    )
                    metrics = detector.update(ear=ear, now=time.monotonic())
                else:
                    metrics = detector.update(ear=None, now=time.monotonic())

                focus_prediction = None
                if focus_bundle is not None:
                    focus_prediction = focus_bundle.detector.update(
                        frame=frame,
                        face_detected=metrics.face_detected,
                    )

                draw_status(frame, metrics, eye_points, focus_prediction)
                cv2.imshow("Study Focus - Drowsiness + Blank Detector", frame)

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        capture.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
