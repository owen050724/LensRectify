# LensRectify

`LensRectify`는 OpenCV 기반 카메라 캘리브레이션 및 렌즈 왜곡 보정 프로젝트입니다.

현재 결과는 `capture_chessboard.py`로 촬영한 체스보드 스냅샷 11장 중, 유효 검출된 8장을 이용해 생성했습니다.

## 폴더 구성

- `capture_chessboard.py`: 체스보드 촬영 및 스냅샷 저장 스크립트입니다.
- `camera_calibration.py`: 체스보드 이미지 폴더 또는 영상에서 코너를 검출해 카메라 내부 파라미터와 왜곡 계수를 계산합니다.
- `distortion_correction.py`: 저장된 캘리브레이션 결과를 사용해 이미지/영상 왜곡을 보정합니다.
- `data/captures/`: 캘리브레이션 입력용 체스보드 사진 폴더입니다.
- `outputs/submission_calibration_result.npz`: 캘리브레이션 결과 파일입니다.
- `outputs/submission_undistorted_preview.png`: 왜곡 보정 전/후 비교 결과 이미지입니다.

## 실행 순서

1. 체스보드 촬영

```bash
python capture_chessboard.py --pattern-cols 10 --pattern-rows 7
```

2. 캘리브레이션 실행

```bash
python camera_calibration.py --input data/captures --pattern-cols 10 --pattern-rows 7 --square-size 1.0 --min-detections 8 --output outputs/submission_calibration_result.json --output-npz outputs/submission_calibration_result.npz --report-markdown outputs/submission_calibration_summary.md --used-inputs-output outputs/submission_used_inputs.txt --save-detections-dir outputs/submission_detections
```

3. 왜곡 보정 실행

```bash
python distortion_correction.py --calibration outputs/submission_calibration_result.npz --input data/captures/chessboard_010.png --output outputs/submission_undistorted_demo.png --side-by-side --preview-output outputs/submission_undistorted_preview.png
```

참고:

- 과제 PDF의 흐름대로 `data/chessboard.avi` 같은 체스보드 영상 입력도 지원합니다.
- 이번 README의 실제 결과는 최신 스냅샷 이미지 세트를 기준으로 정리했습니다.

## 결과물 설명

- `outputs/submission_calibration_result.npz`
  - `K`, `camera_matrix`: 카메라 행렬
  - `dist_coeff`, `dist_coeffs`: 렌즈 왜곡 계수
  - `rmse`, `mean_reprojection_error`: 캘리브레이션 품질 지표
  - `used_inputs`: 실제로 사용된 이미지 목록
- `outputs/submission_calibration_result.json`
  - 캘리브레이션 결과를 사람이 읽기 쉬운 JSON 형식으로 저장합니다.
- `outputs/submission_used_inputs.txt`
  - 실제로 사용된 8장의 이미지 목록을 저장합니다.
- `outputs/submission_undistorted_preview.png`
  - 좌측은 원본 이미지, 우측은 왜곡 보정 이미지입니다.

## 캘리브레이션 결과

| 항목 | 결과 |
|---|---|
| RMSE | `0.382064` |
| Mean reprojection error | `0.382065` |
| fx | `1424.250250` |
| fy | `1423.805543` |
| cx | `671.921288` |
| cy | `338.440846` |
| distortion coefficients | `0.179046, 0.286167, 0.000298, -0.000910, -4.124907` |
| valid detections | `8` |
| attempted frames/images | `11` |
| image size | `1280x720` |
| used patterns | `10x7` |

## 입력 체스보드 이미지

![chess_003](outputs/readme_inputs/chessboard_003.png)
![chess_004](outputs/readme_inputs/chessboard_004.png)
![chess_005](outputs/readme_inputs/chessboard_005.png)
![chess_006](outputs/readme_inputs/chessboard_006.png)
![chess_010](outputs/readme_inputs/chessboard_010.png)

## 왜곡 보정 결과 이미지

![distortion_demo](outputs/submission_undistorted_preview.png)

## 참고

- 현재 체스보드 기준 내부 코너 패턴은 `10 x 7`입니다.
- 다른 체스보드를 사용할 경우 `--pattern-cols`, `--pattern-rows`를 맞게 지정해야 합니다.
- 캘리브레이션에 실제로 사용된 파일 목록은 `outputs/submission_used_inputs.txt`에서 확인할 수 있습니다.
- 현재 프로젝트는 체스보드 이미지 폴더 입력과 체스보드 영상 입력을 모두 지원합니다.



