import argparse
from pathlib import Path

import cv2


WINDOW_NAME = "Chessboard Recorder"
DEFAULT_WIDTH = 1280
DEFAULT_HEIGHT = 720
DEFAULT_FPS = 30.0
UPSCALE_LIMIT_WIDTH = 960
UPSCALE_LIMIT_HEIGHT = 720
UPSCALE_FACTOR = 1.5


def parse_args():
    parser = argparse.ArgumentParser(
        description="Record a chessboard video for camera calibration."
    )
    parser.add_argument(
        "--source",
        default="0",
        help="Camera index or stream URL.",
    )
    parser.add_argument(
        "--output",
        default="data/chessboard.avi",
        help="Output video path for the recorded chessboard sequence.",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=DEFAULT_FPS,
        help="Requested camera FPS and fallback output FPS. Default requests 30.",
    )
    parser.add_argument(
        "--fourcc",
        default="XVID",
        help="FourCC codec for the output AVI file.",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=DEFAULT_WIDTH,
        help="Requested capture width. Default requests 1280.",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=DEFAULT_HEIGHT,
        help="Requested capture height. Default requests 720.",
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
        "--snapshot-dir",
        default="data/captures",
        help="Directory to save original still frames captured with the S key.",
    )
    parser.add_argument(
        "--preview-snapshot-dir",
        default="",
        help="Directory to save preview snapshots. Defaults to <snapshot-dir>/preview.",
    )
    return parser.parse_args()


def parse_source(value):
    try:
        return int(value)
    except ValueError:
        return value


def candidate_patterns(pattern_size):
    swapped = (pattern_size[1], pattern_size[0])
    if swapped == pattern_size:
        return [pattern_size]
    return [pattern_size, swapped]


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
    return True, corners, "findChessboardCorners"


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
    return True, corners.astype("float32"), "findChessboardCornersSB"


def build_search_candidates(gray):
    equalized = cv2.equalizeHist(gray)
    candidates = [
        ("gray", gray, 1.0),
        ("equalized", equalized, 1.0),
    ]

    if gray.shape[1] <= UPSCALE_LIMIT_WIDTH and gray.shape[0] <= UPSCALE_LIMIT_HEIGHT:
        gray_up = cv2.resize(gray, None, fx=UPSCALE_FACTOR, fy=UPSCALE_FACTOR, interpolation=cv2.INTER_CUBIC)
        equalized_up = cv2.resize(equalized, None, fx=UPSCALE_FACTOR, fy=UPSCALE_FACTOR, interpolation=cv2.INTER_CUBIC)
        candidates.extend(
            [
                ("gray_up", gray_up, UPSCALE_FACTOR),
                ("equalized_up", equalized_up, UPSCALE_FACTOR),
            ]
        )

    return candidates


def detect_chessboard(frame, requested_pattern):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    for active_pattern in candidate_patterns(requested_pattern):
        for source_name, candidate_gray, scale in build_search_candidates(gray):
            found, corners, method = try_find_corners_sb(candidate_gray, active_pattern)
            if not found:
                found, corners, method = try_find_corners_classic(candidate_gray, active_pattern)

            if not found:
                continue

            if scale != 1.0:
                corners = corners / scale

            corners = corners.astype("float32")
            corners = refine_corners(gray, corners)
            method_label = f"{method} | pattern={active_pattern[0]}x{active_pattern[1]} | source={source_name}"
            return True, corners, active_pattern, method_label

    return False, None, None, "not detected"


def build_writer(output_path, fourcc_text, fps, frame_size):
    if len(fourcc_text) != 4:
        raise ValueError("FourCC must be exactly 4 characters.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*fourcc_text)
    writer = cv2.VideoWriter(str(output_path), fourcc, fps, frame_size)
    if not writer.isOpened():
        raise RuntimeError(f"Cannot create output video: {output_path}")
    return writer


def draw_overlay(frame, lines, recording, chessboard_found):
    overlay = frame.copy()
    header_color = (0, 0, 255) if recording else (0, 180, 0)
    chessboard_color = (0, 220, 255) if chessboard_found else (120, 120, 120)

    cv2.rectangle(overlay, (0, 0), (frame.shape[1], 150), (20, 20, 20), -1)
    frame[:] = cv2.addWeighted(overlay, 0.45, frame, 0.55, 0)

    cv2.circle(frame, (24, 24), 8, header_color, -1)
    cv2.putText(frame, "REC" if recording else "PREVIEW", (42, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (240, 240, 240), 2, cv2.LINE_AA)
    cv2.putText(frame, f"Chessboard: {'FOUND' if chessboard_found else 'NOT FOUND'}", (190, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, chessboard_color, 2, cv2.LINE_AA)

    y = 58
    for line in lines:
        cv2.putText(frame, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (235, 235, 235), 1, cv2.LINE_AA)
        y += 24


def main():
    args = parse_args()
    source = parse_source(args.source)
    pattern_size = (args.pattern_cols, args.pattern_rows)
    output_path = Path(args.output)
    snapshot_dir = Path(args.snapshot_dir)
    preview_snapshot_dir = Path(args.preview_snapshot_dir) if args.preview_snapshot_dir else snapshot_dir / "preview"

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open source: {source}")

    if args.width > 0:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    if args.height > 0:
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    if args.fps > 0:
        cap.set(cv2.CAP_PROP_FPS, args.fps)

    actual_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    actual_fps = cap.get(cv2.CAP_PROP_FPS)
    print(f"[INFO] Requested capture size: {args.width}x{args.height}")
    print(f"[INFO] Actual capture size: {actual_width}x{actual_height}")
    print(f"[INFO] Requested FPS: {args.fps:.2f}")
    print(f"[INFO] Actual camera FPS: {actual_fps:.2f}")

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)

    print("SPACE: start/stop recording the chessboard video")
    print("S: save the original frame and the preview frame regardless of detection")
    print("ESC: exit")

    recording = False
    writer = None
    saved_snapshots = 0
    written_frames = 0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("[WARN] Failed to read a frame from the camera.")
                break

            found, corners, used_pattern, detection_method = detect_chessboard(frame, pattern_size)

            preview = frame.copy()
            if found:
                cv2.drawChessboardCorners(preview, used_pattern, corners, found)

            frame_height, frame_width = frame.shape[:2]
            detected_fps = cap.get(cv2.CAP_PROP_FPS)
            output_fps = detected_fps if detected_fps and detected_fps > 1.0 else args.fps

            lines = [
                f"Output: {output_path}",
                f"Resolution: {frame_width}x{frame_height} | FPS: {output_fps:.2f} | Saved frames: {written_frames}",
                f"Detection: {detection_method}",
                "Move the board across the center and edges with different distances and tilt angles.",
                "Keys: SPACE record toggle | S snapshot | ESC exit",
            ]
            draw_overlay(preview, lines, recording, found)
            cv2.imshow(WINDOW_NAME, preview)

            if recording:
                if writer is None:
                    writer = build_writer(output_path, args.fourcc, output_fps, (frame_width, frame_height))
                    print(f"[INFO] Recording started: {output_path}")
                writer.write(frame)
                written_frames += 1

            key = cv2.waitKey(1) & 0xFF
            if key == 27:
                break
            if key == 32:
                recording = not recording
                state = "ON" if recording else "OFF"
                print(f"[INFO] Recording: {state}")
            if key in (ord("s"), ord("S")):
                snapshot_dir.mkdir(parents=True, exist_ok=True)
                preview_snapshot_dir.mkdir(parents=True, exist_ok=True)

                snapshot_stem = f"chessboard_{saved_snapshots:03d}"
                snapshot_path = snapshot_dir / f"{snapshot_stem}.png"
                preview_snapshot_path = preview_snapshot_dir / f"{snapshot_stem}_preview.png"

                cv2.imwrite(str(snapshot_path), frame)
                cv2.imwrite(str(preview_snapshot_path), preview)
                saved_snapshots += 1

                detection_state = "FOUND" if found else "NOT_FOUND"
                print(f"[INFO] Saved original snapshot: {snapshot_path} ({detection_state})")
                print(f"[INFO] Saved preview snapshot: {preview_snapshot_path} ({detection_state})")
    finally:
        if writer is not None:
            writer.release()
        cap.release()
        cv2.destroyAllWindows()

    if written_frames == 0:
        print("[INFO] No video frames were recorded.")
    else:
        print(f"[INFO] Saved {written_frames} frames to: {output_path}")


if __name__ == "__main__":
    main()





