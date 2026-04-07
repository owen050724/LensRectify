import argparse
import json
from pathlib import Path

import cv2
import numpy as np


VIDEO_EXTENSIONS = {".avi", ".mp4", ".mov", ".mkv", ".wmv", ".m4v"}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Calibrate a camera from a chessboard video (recommended) or a folder of images."
    )
    parser.add_argument(
        "--input",
        required=True,
        help="Path to a recorded chessboard video file or a directory containing chessboard images.",
    )
    parser.add_argument(
        "--pattern-cols",
        type=int,
        default=10,
        help="Number of inner corners along the board width.",
    )
    parser.add_argument(
        "--pattern-rows",
        type=int,
        default=7,
        help="Number of inner corners along the board height.",
    )
    parser.add_argument(
        "--square-size",
        type=float,
        default=1.0,
        help="Real-world chessboard square size in any unit.",
    )
    parser.add_argument(
        "--frame-step",
        type=int,
        default=10,
        help="Use one frame every N frames when reading a video.",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=120,
        help="Maximum number of frames/images to consider.",
    )
    parser.add_argument(
        "--min-detections",
        type=int,
        default=8,
        help="Minimum valid chessboard detections required to calibrate.",
    )
    parser.add_argument(
        "--output",
        default="outputs/calibration_result.json",
        help="Path to save the calibration result JSON file.",
    )
    parser.add_argument(
        "--output-npz",
        default="outputs/calibration_result.npz",
        help="Path to save the calibration result NPZ file.",
    )
    parser.add_argument(
        "--report-markdown",
        default="outputs/calibration_summary.md",
        help="Path to save a Markdown summary snippet for the README.",
    )
    parser.add_argument(
        "--used-inputs-output",
        default="outputs/used_inputs.txt",
        help="Path to save the list of images or video frames used for calibration.",
    )
    parser.add_argument(
        "--save-detections-dir",
        default="outputs/detections",
        help="Directory to save preview images with detected chessboard corners.",
    )
    return parser.parse_args()


def candidate_patterns(pattern_size):
    swapped = (pattern_size[1], pattern_size[0])
    if swapped == pattern_size:
        return [pattern_size]
    return [pattern_size, swapped]


def make_object_points(pattern_size, square_size):
    cols, rows = pattern_size
    objp = np.zeros((rows * cols, 3), np.float32)
    objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2)
    objp *= square_size
    return objp


def iter_input_frames(input_path, frame_step, max_frames):
    input_path = Path(input_path)
    if not input_path.exists():
        raise FileNotFoundError(f"Input not found: {input_path}")

    if input_path.is_dir():
        image_paths = sorted([p for p in input_path.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS])
        if not image_paths:
            raise RuntimeError(f"No images found in directory: {input_path}")
        for image_path in image_paths[:max_frames]:
            frame = cv2.imread(str(image_path))
            if frame is None:
                continue
            yield str(image_path), frame, image_path.stem
        return

    if input_path.suffix.lower() not in VIDEO_EXTENSIONS:
        raise RuntimeError("Input must be a video file or a directory of images.")

    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {input_path}")

    frame_index = 0
    emitted = 0
    try:
        while emitted < max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            if frame_index % frame_step == 0:
                frame_tag = f"{input_path}#frame={frame_index}"
                yield frame_tag, frame, f"frame_{frame_index:05d}"
                emitted += 1
            frame_index += 1
    finally:
        cap.release()


def refine_corners(gray, corners):
    criteria = (
        cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
        30,
        0.001,
    )
    return cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)


def try_find_corners_classic(gray, pattern_size):
    flags = cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE
    found, corners = cv2.findChessboardCorners(gray, pattern_size, flags)
    if not found:
        return False, None, None
    return True, refine_corners(gray, corners), "findChessboardCorners"


def try_find_corners_sb(gray, pattern_size):
    if not hasattr(cv2, "findChessboardCornersSB"):
        return False, None, None

    flags = 0
    for attr_name in ("CALIB_CB_NORMALIZE_IMAGE", "CALIB_CB_EXHAUSTIVE", "CALIB_CB_ACCURACY"):
        if hasattr(cv2, attr_name):
            flags |= getattr(cv2, attr_name)

    found, corners = cv2.findChessboardCornersSB(gray, pattern_size, flags)
    if not found:
        return False, None, None
    return True, corners.astype(np.float32), "findChessboardCornersSB"


def detect_corners(frame, pattern_size):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    equalized = cv2.equalizeHist(gray)

    for active_pattern in candidate_patterns(pattern_size):
        for candidate in (gray, equalized):
            found, corners, method = try_find_corners_sb(candidate, active_pattern)
            if found:
                return True, corners, gray, method, active_pattern

        for candidate in (gray, equalized):
            found, corners, method = try_find_corners_classic(candidate, active_pattern)
            if found:
                return True, corners, gray, method, active_pattern

    return False, None, gray, None, None


def save_detection_preview(output_dir, frame, pattern_size, corners, stem, method):
    output_dir.mkdir(parents=True, exist_ok=True)
    preview = frame.copy()
    cv2.drawChessboardCorners(preview, pattern_size, corners, True)
    label = f"{method} | pattern={pattern_size[0]}x{pattern_size[1]}"
    cv2.putText(preview, label, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA)
    cv2.imwrite(str(output_dir / f"{stem}.png"), preview)


def compute_mean_reprojection_error(objpoints, imgpoints, rvecs, tvecs, camera_matrix, dist_coeffs):
    total_error = 0.0
    total_points = 0
    per_view_errors = []

    for objp, corners, rvec, tvec in zip(objpoints, imgpoints, rvecs, tvecs):
        projected, _ = cv2.projectPoints(objp, rvec, tvec, camera_matrix, dist_coeffs)
        error = cv2.norm(corners, projected, cv2.NORM_L2)
        num_points = len(projected)
        total_error += error * error
        total_points += num_points
        per_view_errors.append(float(np.sqrt((error * error) / num_points)))

    mean_error = float(np.sqrt(total_error / total_points)) if total_points else 0.0
    return mean_error, per_view_errors


def save_markdown_summary(result, output_path):
    camera_matrix = np.array(result["camera_matrix"], dtype=np.float64)
    fx = camera_matrix[0, 0]
    fy = camera_matrix[1, 1]
    cx = camera_matrix[0, 2]
    cy = camera_matrix[1, 2]
    dist_coeffs = ", ".join(f"{value:.6f}" for value in result["dist_coeffs"])

    markdown = "\n".join(
        [
            "| 항목 | 결과 |",
            "|---|---|",
            f"| RMSE | `{result['rmse']:.6f}` |",
            f"| Mean reprojection error | `{result['mean_reprojection_error']:.6f}` |",
            f"| fx | `{fx:.6f}` |",
            f"| fy | `{fy:.6f}` |",
            f"| cx | `{cx:.6f}` |",
            f"| cy | `{cy:.6f}` |",
            f"| distortion coefficients | `{dist_coeffs}` |",
            f"| valid detections | `{result['num_valid_detections']}` |",
            f"| attempted frames/images | `{result['num_attempted_frames_or_images']}` |",
            f"| image size | `{result['image_size']['width']}x{result['image_size']['height']}` |",
            f"| used patterns | `{result['used_patterns']}` |",
        ]
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(markdown + "\n", encoding="utf-8")


def save_used_inputs(used_inputs, output_path):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(used_inputs) + "\n", encoding="utf-8")


def calibrate_from_input(args):
    requested_pattern = (args.pattern_cols, args.pattern_rows)
    object_points_cache = {
        pattern: make_object_points(pattern, args.square_size)
        for pattern in candidate_patterns(requested_pattern)
    }

    objpoints = []
    imgpoints = []
    image_size = None
    accepted = 0
    attempted = 0
    save_dir = Path(args.save_detections_dir)
    method_counts = {}
    pattern_counts = {}
    used_inputs = []

    for sample_id, frame, stem in iter_input_frames(args.input, args.frame_step, args.max_frames):
        attempted += 1
        found, corners, gray, method, used_pattern = detect_corners(frame, requested_pattern)
        if not found:
            continue

        image_size = (gray.shape[1], gray.shape[0])
        objpoints.append(object_points_cache[used_pattern].copy())
        imgpoints.append(corners)
        accepted += 1
        used_inputs.append(sample_id)
        method_counts[method] = method_counts.get(method, 0) + 1
        pattern_key = f"{used_pattern[0]}x{used_pattern[1]}"
        pattern_counts[pattern_key] = pattern_counts.get(pattern_key, 0) + 1
        save_detection_preview(save_dir, frame, used_pattern, corners, stem, method)

    if accepted < args.min_detections:
        raise RuntimeError(
            f"Not enough valid detections: {accepted} found, need at least {args.min_detections}."
        )
    if image_size is None:
        raise RuntimeError("Failed to determine image size from input.")

    rmse, camera_matrix, dist_coeffs, rvecs, tvecs = cv2.calibrateCamera(
        objpoints,
        imgpoints,
        image_size,
        None,
        None,
    )
    mean_reprojection_error, per_view_errors = compute_mean_reprojection_error(
        objpoints,
        imgpoints,
        rvecs,
        tvecs,
        camera_matrix,
        dist_coeffs,
    )

    result = {
        "input": str(args.input),
        "requested_pattern_size": {
            "cols": args.pattern_cols,
            "rows": args.pattern_rows,
        },
        "rmse": float(rmse),
        "mean_reprojection_error": mean_reprojection_error,
        "per_view_errors": per_view_errors,
        "square_size": float(args.square_size),
        "image_size": {
            "width": int(image_size[0]),
            "height": int(image_size[1]),
        },
        "camera_matrix": camera_matrix.tolist(),
        "dist_coeffs": dist_coeffs.reshape(-1).tolist(),
        "num_valid_detections": accepted,
        "num_attempted_frames_or_images": attempted,
        "detection_methods": method_counts,
        "used_patterns": pattern_counts,
        "used_inputs": used_inputs,
        "rvecs": [r.reshape(-1).tolist() for r in rvecs],
        "tvecs": [t.reshape(-1).tolist() for t in tvecs],
    }
    return result, camera_matrix, dist_coeffs


def print_summary(result):
    camera_matrix = np.array(result["camera_matrix"], dtype=np.float64)
    dist_coeffs = np.array(result["dist_coeffs"], dtype=np.float64)
    fx = camera_matrix[0, 0]
    fy = camera_matrix[1, 1]
    cx = camera_matrix[0, 2]
    cy = camera_matrix[1, 2]

    print(f"RMSE: {result['rmse']:.6f}")
    print(f"Mean reprojection error: {result['mean_reprojection_error']:.6f}")
    print(f"Valid detections: {result['num_valid_detections']}")
    print(f"Attempted frames/images: {result['num_attempted_frames_or_images']}")
    print(f"Image size: {result['image_size']['width']}x{result['image_size']['height']}")
    print(f"fx: {fx:.6f}")
    print(f"fy: {fy:.6f}")
    print(f"cx: {cx:.6f}")
    print(f"cy: {cy:.6f}")
    print(f"distortion coefficients: {dist_coeffs.tolist()}")
    print(f"Detection methods: {result['detection_methods']}")
    print(f"Used patterns: {result['used_patterns']}")
    print(f"Used inputs: {len(result['used_inputs'])}")


def save_outputs(result, camera_matrix, dist_coeffs, args):
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2), encoding="utf-8")

    npz_path = Path(args.output_npz)
    npz_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        str(npz_path),
        K=camera_matrix,
        camera_matrix=camera_matrix,
        dist_coeff=dist_coeffs,
        dist_coeffs=dist_coeffs,
        requested_pattern=np.array([
            result["requested_pattern_size"]["cols"],
            result["requested_pattern_size"]["rows"],
        ], dtype=np.int32),
        square_size=np.array([result["square_size"]], dtype=np.float64),
        rmse=np.array([result["rmse"]], dtype=np.float64),
        mean_reprojection_error=np.array([result["mean_reprojection_error"]], dtype=np.float64),
        used_inputs=np.array(result["used_inputs"]),
    )

    report_path = Path(args.report_markdown)
    save_markdown_summary(result, report_path)

    used_inputs_path = Path(args.used_inputs_output)
    save_used_inputs(result["used_inputs"], used_inputs_path)

    print(f"Saved calibration result to: {output_path}")
    print(f"Saved calibration result NPZ to: {npz_path}")
    print(f"Saved Markdown summary to: {report_path}")
    print(f"Saved used inputs list to: {used_inputs_path}")
    print(f"Saved detection previews to: {Path(args.save_detections_dir)}")


def main():
    args = parse_args()
    result, camera_matrix, dist_coeffs = calibrate_from_input(args)
    print_summary(result)
    save_outputs(result, camera_matrix, dist_coeffs, args)


if __name__ == "__main__":
    main()


