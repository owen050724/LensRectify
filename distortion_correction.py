import argparse
import json
from pathlib import Path

import cv2
import numpy as np


VIDEO_EXTENSIONS = {".avi", ".mp4", ".mov", ".mkv", ".wmv", ".m4v"}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}
WINDOW_NAME = "Distortion Correction"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Undistort an image, video, or live camera feed using a calibration JSON or NPZ file."
    )
    parser.add_argument(
        "--calibration",
        required=True,
        help="Path to the calibration_result.json or calibration_result.npz file.",
    )
    parser.add_argument(
        "--input",
        required=True,
        help="Input image/video path or camera index such as 0.",
    )
    parser.add_argument(
        "--output",
        default="outputs/undistorted_output",
        help="Output file path. Images keep the exact path; videos default to .avi if no suffix is given.",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.0,
        help="Alpha for getOptimalNewCameraMatrix. 0 crops more, 1 keeps more FOV.",
    )
    parser.add_argument(
        "--side-by-side",
        action="store_true",
        help="Save original and undistorted results side by side with labels.",
    )
    parser.add_argument(
        "--preview-output",
        default="",
        help="Optional image path to save a single comparison frame for the README.",
    )
    parser.add_argument(
        "--show-window",
        action="store_true",
        help="Display an OpenCV preview window while processing.",
    )
    return parser.parse_args()


def load_calibration(path):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Calibration file not found: {path}")

    if path.suffix.lower() == ".npz":
        data = np.load(str(path), allow_pickle=True)
        camera_matrix = data["camera_matrix"] if "camera_matrix" in data else data["K"]
        dist_coeffs = data["dist_coeffs"] if "dist_coeffs" in data else data["dist_coeff"]
        return np.array(camera_matrix, dtype=np.float64), np.array(dist_coeffs, dtype=np.float64).reshape(-1, 1)

    data = json.loads(path.read_text(encoding="utf-8"))
    camera_matrix = np.array(data["camera_matrix"], dtype=np.float64)
    dist_coeffs = np.array(data["dist_coeffs"], dtype=np.float64).reshape(-1, 1)
    return camera_matrix, dist_coeffs


def build_undistorter(camera_matrix, dist_coeffs, image_size, alpha, map_cache):
    cache_key = (image_size[0], image_size[1], float(alpha))
    cached = map_cache.get(cache_key)
    if cached is not None:
        return cached

    width, height = image_size
    new_camera_matrix, roi = cv2.getOptimalNewCameraMatrix(
        camera_matrix,
        dist_coeffs,
        (width, height),
        alpha,
        (width, height),
    )
    map_x, map_y = cv2.initUndistortRectifyMap(
        camera_matrix,
        dist_coeffs,
        None,
        new_camera_matrix,
        (width, height),
        cv2.CV_32FC1,
    )
    cached = (roi, map_x, map_y)
    map_cache[cache_key] = cached
    return cached


def undistort_frame(frame, map_x, map_y, roi):
    undistorted = cv2.remap(frame, map_x, map_y, cv2.INTER_LINEAR)
    x, y, w, h = roi
    if w > 0 and h > 0:
        undistorted = undistorted[y : y + h, x : x + w]
    return undistorted


def add_panel_label(image, text):
    labeled = image.copy()
    cv2.rectangle(labeled, (0, 0), (220, 40), (20, 20, 20), -1)
    cv2.putText(labeled, text, (10, 27), cv2.FONT_HERSHEY_DUPLEX, 0.75, (0, 255, 180), 1, cv2.LINE_AA)
    return labeled


def compose_side_by_side(original, undistorted):
    target_height = min(original.shape[0], undistorted.shape[0])
    original_resized = cv2.resize(
        original,
        (int(original.shape[1] * target_height / original.shape[0]), target_height),
    )
    undistorted_resized = cv2.resize(
        undistorted,
        (int(undistorted.shape[1] * target_height / undistorted.shape[0]), target_height),
    )
    left = add_panel_label(original_resized, "Original")
    right = add_panel_label(undistorted_resized, "Undistorted")
    return np.hstack([left, right])


def maybe_save_preview(preview_output, frame, saved_flag):
    if saved_flag or not preview_output:
        return saved_flag
    preview_path = Path(preview_output)
    preview_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(preview_path), frame)
    print(f"Saved preview image to: {preview_path}")
    return True


def show_frame(frame, enabled):
    if not enabled:
        return False
    cv2.imshow(WINDOW_NAME, frame)
    key = cv2.waitKey(1) & 0xFF
    return key == 27


def process_image(input_path, output_path, preview_output, camera_matrix, dist_coeffs, alpha, side_by_side, show_window):
    frame = cv2.imread(str(input_path))
    if frame is None:
        raise RuntimeError(f"Cannot read image: {input_path}")

    h, w = frame.shape[:2]
    map_cache = {}
    roi, map_x, map_y = build_undistorter(camera_matrix, dist_coeffs, (w, h), alpha, map_cache)
    undistorted = undistort_frame(frame, map_x, map_y, roi)
    result = compose_side_by_side(frame, undistorted) if side_by_side else undistorted

    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), result)
    print(f"Saved undistorted image to: {output_path}")
    maybe_save_preview(preview_output, result, False)

    if show_window:
        cv2.imshow(WINDOW_NAME, result)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


def process_video(input_path, output_path, preview_output, camera_matrix, dist_coeffs, alpha, side_by_side, show_window):
    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {input_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    writer = None
    map_cache = {}
    preview_saved = False
    frame_count = 0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            h, w = frame.shape[:2]
            roi, map_x, map_y = build_undistorter(camera_matrix, dist_coeffs, (w, h), alpha, map_cache)
            undistorted = undistort_frame(frame, map_x, map_y, roi)
            result = compose_side_by_side(frame, undistorted) if side_by_side else undistorted

            if writer is None:
                output_path.parent.mkdir(parents=True, exist_ok=True)
                fourcc = cv2.VideoWriter_fourcc(*"XVID")
                writer = cv2.VideoWriter(str(output_path), fourcc, fps, (result.shape[1], result.shape[0]))
                if not writer.isOpened():
                    raise RuntimeError(f"Cannot create output video: {output_path}")

            writer.write(result)
            frame_count += 1
            preview_saved = maybe_save_preview(preview_output, result, preview_saved)

            if show_frame(result, show_window):
                break
    finally:
        if writer is not None:
            writer.release()
        cap.release()
        cv2.destroyAllWindows()

    print(f"Saved undistorted video to: {output_path} (frames: {frame_count})")


def process_camera(camera_index, output_path, preview_output, camera_matrix, dist_coeffs, alpha, side_by_side, show_window):
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open camera index: {camera_index}")

    writer = None
    map_cache = {}
    preview_saved = False
    frame_count = 0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            h, w = frame.shape[:2]
            roi, map_x, map_y = build_undistorter(camera_matrix, dist_coeffs, (w, h), alpha, map_cache)
            undistorted = undistort_frame(frame, map_x, map_y, roi)
            result = compose_side_by_side(frame, undistorted) if side_by_side else undistorted

            if writer is None:
                output_path.parent.mkdir(parents=True, exist_ok=True)
                fourcc = cv2.VideoWriter_fourcc(*"XVID")
                writer = cv2.VideoWriter(str(output_path), fourcc, 30.0, (result.shape[1], result.shape[0]))
                if not writer.isOpened():
                    raise RuntimeError(f"Cannot create output video: {output_path}")

            writer.write(result)
            frame_count += 1
            preview_saved = maybe_save_preview(preview_output, result, preview_saved)

            if show_frame(result, True):
                break
    finally:
        if writer is not None:
            writer.release()
        cap.release()
        cv2.destroyAllWindows()

    print(f"Saved undistorted live capture to: {output_path} (frames: {frame_count})")


def normalize_output_path(output_arg, input_arg):
    output_path = Path(output_arg)
    if output_path.suffix:
        return output_path

    input_path = Path(input_arg)
    if input_arg.isdigit():
        return output_path.with_suffix(".avi")
    if input_path.suffix.lower() in IMAGE_EXTENSIONS:
        return output_path.with_suffix(".png")
    return output_path.with_suffix(".avi")


def main():
    args = parse_args()
    camera_matrix, dist_coeffs = load_calibration(args.calibration)
    output_path = normalize_output_path(args.output, args.input)

    if args.input.isdigit():
        process_camera(
            int(args.input),
            output_path,
            args.preview_output,
            camera_matrix,
            dist_coeffs,
            args.alpha,
            args.side_by_side,
            args.show_window,
        )
        return

    input_path = Path(args.input)
    suffix = input_path.suffix.lower()
    if suffix in IMAGE_EXTENSIONS:
        process_image(
            input_path,
            output_path,
            args.preview_output,
            camera_matrix,
            dist_coeffs,
            args.alpha,
            args.side_by_side,
            args.show_window,
        )
        return
    if suffix in VIDEO_EXTENSIONS:
        process_video(
            input_path,
            output_path,
            args.preview_output,
            camera_matrix,
            dist_coeffs,
            args.alpha,
            args.side_by_side,
            args.show_window,
        )
        return

    raise RuntimeError("Input must be an image, video, or a camera index such as 0.")


if __name__ == "__main__":
    main()

