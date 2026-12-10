"""Pose-guided rendering for tops and long catalog garments."""

import base64
from functools import lru_cache
from threading import Lock

import cv2
import mediapipe as mp
import numpy as np

from src.commerce.catalog import LONG_TRY_ON_CATEGORIES, ROOT, Product, recommend_size
from src.commerce.tryon_refiner import research_preview
from src.measurement.body_measure import PhotoPoseError
from src.tryon.engine import remove_background
from src.tryon.photos import decode_photo


pose_api = mp.solutions.pose
garment_lock = Lock()


def detect_pose(image: np.ndarray):
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    with pose_api.Pose(static_image_mode=True, model_complexity=1) as pose:
        result = pose.process(rgb)
    if not result.pose_landmarks:
        raise PhotoPoseError("Stand facing the camera with your shoulders and hips visible.")
    return result.pose_landmarks.landmark


def point(landmarks, name: str, image: np.ndarray, visibility: float = .55):
    landmark = landmarks[pose_api.PoseLandmark[name].value]
    if landmark.visibility < visibility or not (0 <= landmark.x <= 1 and 0 <= landmark.y <= 1):
        return None
    return np.array([landmark.x * (image.shape[1] - 1), landmark.y * (image.shape[0] - 1)], dtype=np.float32)


@lru_cache(maxsize=16)
def garment_cutout(path: str) -> np.ndarray:
    if path == "asset/kurta.jpg":
        # The supplied kurta image is on a model. Its prepared polygon excludes the head and trousers.
        image = cv2.imread(str(ROOT / path))
        outline = np.array([
            [.43, .148], [.55, .157], [.68, .196], [.725, .30], [.73, .40],
            [.69, .50], [.724, .67], [.62, .705], [.482, .754], [.355, .692],
            [.34, .587], [.374, .46], [.281, .398], [.275, .343], [.30, .247],
            [.345, .194],
        ])
        alpha = np.zeros(image.shape[:2], dtype=np.uint8)
        scale = np.array([image.shape[1], image.shape[0]])
        cv2.fillPoly(alpha, [np.rint(outline * scale).astype(np.int32)], 255, lineType=cv2.LINE_AA)
        hands = np.zeros_like(alpha)
        cv2.fillPoly(hands, [np.rint(np.array([
            [.438, .446], [.487, .426], [.555, .428], [.583, .455],
            [.548, .493], [.474, .492], [.435, .469],
        ]) * scale).astype(np.int32)], 255)
        image = cv2.inpaint(image, hands, 5, cv2.INPAINT_TELEA)
        cutout = np.dstack((image, alpha))
    else:
        cutout = remove_background(ROOT / path)

    mask = (cutout[:, :, 3] > 30).astype(np.uint8)
    x, y, width, height = cv2.boundingRect(mask)
    if min(width, height) < 2:
        raise RuntimeError("The garment mask is empty.")
    return cutout[y:y + height, x:x + width].copy()


def target_anchors(landmarks, image: np.ndarray, long_garment: bool):
    names = ("LEFT_SHOULDER", "RIGHT_SHOULDER", "LEFT_HIP", "RIGHT_HIP")
    body = [point(landmarks, name, image) for name in names]
    if any(item is None for item in body):
        raise PhotoPoseError("Keep both shoulders and hips in frame for the preview.")
    left, right = sorted(body[:2], key=lambda value: value[0])
    hip_left, hip_right = sorted(body[2:], key=lambda value: value[0])
    shoulders = right - left
    shoulder_width = np.linalg.norm(shoulders)
    hips = (hip_left + hip_right) / 2
    torso = hips - (left + right) / 2
    if shoulder_width < image.shape[1] * .055 or torso[1] < image.shape[0] * .055:
        raise PhotoPoseError("Stand upright and face the camera from a comfortable distance.")
    if abs(shoulders[1]) > shoulder_width * .48:
        raise PhotoPoseError("Keep your shoulders level and face the camera.")
    hem = torso * (.62 if long_garment else .04)
    return np.float32([
        left - shoulders * .08 - torso * .025,
        right + shoulders * .08 - torso * .025,
        hip_right + shoulders * .075 + hem,
        hip_left - shoulders * .075 + hem,
    ]), shoulder_width


def long_garment_transform(
    pose, image: np.ndarray, cutout: np.ndarray, shoulders: np.ndarray, category: str, maxi: bool,
) -> np.ndarray:
    """Map the garment's shoulder seams and hem to the shopper's pose."""
    left, right = shoulders[:2]
    shoulder_center = (left + right) / 2
    knees = [point(pose, f"{side}_KNEE", image, .45) for side in ("LEFT", "RIGHT")]
    if any(knee is None for knee in knees):
        raise PhotoPoseError("Show both knees in a front-facing full-body photo.")
    knee_center = np.mean(knees, axis=0)

    if category == "kurta":
        hem = shoulder_center + (knee_center - shoulder_center) * .97
    else:
        ankles = [point(pose, f"{side}_ANKLE", image, .45) for side in ("LEFT", "RIGHT")]
        if any(ankle is None for ankle in ankles):
            raise PhotoPoseError("Show both ankles in a front-facing full-body photo.")
        ankle_center = np.mean(ankles, axis=0)
        if ankle_center[1] <= knee_center[1]:
            raise PhotoPoseError("Stand upright with both feet on the ground for the preview.")
        length = .95 if category == "abaya" or maxi else .52
        hem = knee_center + (ankle_center - knee_center) * length

    if hem[1] <= shoulders[2:, 1].mean():
        raise PhotoPoseError("Stand upright with your legs visible below your hips.")

    height, width = cutout.shape[:2]
    shoulder_row = round((height - 1) * .11)
    band = cutout[max(0, shoulder_row - 2):shoulder_row + 3, :, 3]
    columns = np.flatnonzero(np.any(band > 100, axis=0))
    if len(columns) >= 2:
        start, end = np.percentile(columns, [5, 95])
    else:
        start, end = .18 * width, .82 * width
    source = np.float32([[start, shoulder_row], [end, shoulder_row], [(start + end) / 2, height - 1]])
    return cv2.getAffineTransform(source, np.float32([left, right, hem]))


def foreground_arms(
    landmarks, image: np.ndarray, destination: np.ndarray, shoulder_width: float, *, crossing_only: bool = False,
) -> np.ndarray:
    mask = np.zeros(image.shape[:2], dtype=np.uint8)
    center_x = destination[:2, 0].mean()
    for side in ("LEFT", "RIGHT"):
        elbow = point(landmarks, f"{side}_ELBOW", image, .65)
        wrist = point(landmarks, f"{side}_WRIST", image, .65)
        if elbow is None or wrist is None:
            continue
        if crossing_only and abs(wrist[0] - center_x) > shoulder_width * .36:
            continue
        if cv2.pointPolygonTest(destination, tuple(map(float, wrist)), False) < 0:
            continue
        thickness = max(3, round(shoulder_width * .13))
        cv2.line(mask, tuple(elbow.astype(int)), tuple(wrist.astype(int)), 255, thickness, cv2.LINE_AA)
        cv2.circle(mask, tuple(wrist.astype(int)), thickness // 2, 255, -1, cv2.LINE_AA)
    return cv2.GaussianBlur(mask, (5, 5), 0)


def fit_from_pose(product: Product, landmarks, image: np.ndarray, height_cm: float, fit: str) -> dict | None:
    names = ("LEFT_SHOULDER", "RIGHT_SHOULDER", "LEFT_HIP", "RIGHT_HIP", "NOSE", "LEFT_HEEL", "RIGHT_HEEL")
    body = [point(landmarks, name, image) for name in names]
    if any(item is None for item in body):
        return None
    left, right, hip_left, hip_right, nose, left_heel, right_heel = body
    heel = max(left_heel[1], right_heel[1])
    if not nose[1] < (left[1] + right[1]) / 2 < (hip_left[1] + hip_right[1]) / 2 < heel:
        return None
    pixels_per_body_height = (heel - nose[1]) * 1.08
    if pixels_per_body_height < image.shape[0] * .30:
        return None
    shoulder = float(np.linalg.norm(left - right) * height_cm / pixels_per_body_height)
    hip = float(np.linalg.norm(hip_left - hip_right) * height_cm / pixels_per_body_height)
    return recommend_size(product, shoulder, hip, fit)


def encode_jpeg(image: np.ndarray) -> str:
    ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise RuntimeError("Could not encode try-on results.")
    return "data:image/jpeg;base64," + base64.b64encode(encoded).decode("ascii")


def composite_garment(
    image: np.ndarray, pose, cutout: np.ndarray, *, long_garment: bool = False,
    catalog_style: str | None = None, maxi: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the original renderer's preview and editable garment alpha."""
    destination, shoulder_width = target_anchors(pose, image, long_garment)
    gh, gw = cutout.shape[:2]
    # Premultiply RGB before interpolation so transparent edge pixels do not create halos.
    garment = cutout.astype(np.float32) / 255
    garment[:, :, :3] *= garment[:, :, 3:4]
    frame_size = (image.shape[1], image.shape[0])
    if catalog_style:
        transform = long_garment_transform(pose, image, cutout, destination, catalog_style, maxi)
        bounds = np.float32([[[0, 0], [gw - 1, 0], [gw - 1, gh - 1], [0, gh - 1]]])
        destination = cv2.transform(bounds, transform)[0]
        warped = cv2.warpAffine(garment, transform, frame_size)
    else:
        inset = .20 if long_garment else .23
        source = np.float32([
            [gw * inset, gh * .13], [gw * (1 - inset), gh * .13],
            [gw * .77, gh * .94], [gw * .23, gh * .94],
        ])
        position = cv2.getPerspectiveTransform(source, destination)
        warped = cv2.warpPerspective(garment, position, frame_size)
    occlusion = foreground_arms(
        pose, image, destination, shoulder_width, crossing_only=catalog_style is not None,
    )[:, :, None] / 255
    alpha = warped[:, :, 3:4] * (1 - occlusion)
    blended = image * (1 - alpha) + warped[:, :, :3] * 255 * (1 - occlusion)
    return blended.clip(0, 255).astype(np.uint8), alpha[:, :, 0].astype(np.float32)


def render(upload: bytes, product: Product, height_cm: float, fit: str) -> dict:
    image = decode_photo(upload)
    pose = detect_pose(image)
    with garment_lock:
        cutout = garment_cutout(product.image)
    original_kurta = product.image == "asset/kurta.jpg"
    catalog_style = product.category if product.category in LONG_TRY_ON_CATEGORIES and not original_kurta else None
    baseline, alpha = composite_garment(
        image, pose, cutout, long_garment=original_kurta, catalog_style=catalog_style, maxi="maxi" in product.tags,
    )
    refined = research_preview(baseline, alpha) if product.category == "top" else None
    return {
        "product_id": product.id,
        "original": encode_jpeg(image),
        "preview": encode_jpeg(baseline),
        "refined_preview": encode_jpeg(refined) if refined is not None else None,
        "fit": fit_from_pose(product, pose, image, height_cm, fit) if product.chart else None,
        "method": "pose_and_garment_mask",
    }
