"""Canonical-scale, normalized-length test-touch inference (residual regressor)."""
from dataclasses import asdict, dataclass
from pathlib import Path
import json
import re

import cv2
import numpy as np
import torch
from torch import nn
import segmentation_models_pytorch as smp


@dataclass(frozen=True)
class PipelineConfig:
    prediction_threshold: float = 0.22
    open_length: int = 35
    close_length: int = 60
    minimum_width_px: int = 50
    minimum_area_px: int = 100
    reg_out_h: int = 256
    reg_out_w: int = 256
    canonical_width: int = 2048


def is_middle_image(name):
    token = re.sub(r"[^a-z0-9]", "", str(name).replace("\\", "/").rsplit("/", 1)[-1].casefold())
    return any(marker in token for marker in ("inthemiddle", "inmiddle", "intheiddle"))


FRAME_BORDER_POLICY = (
    "Exclude frame-touching predicted components; flag rejected "
    "candidates below the selected touch."
)
MM_FEATURE_SCALE = 10.0   # mm-valued regressor inputs are divided by this
SCALAR_ORDER = ["length_frac", "seg_length_mm/10", "fov_mm/10", "x1_frac", "x2_frac", "y_frac"]


def canonical_shape(height, width, canonical_width=2048):
    """(height, width) after resizing to the canonical width, keeping the aspect ratio."""
    return int(round(height * canonical_width / width)), int(canonical_width)


def to_canonical(array, canonical_width=2048, is_mask=False):
    """Resize an image or mask to the canonical width. Masks use nearest-neighbour."""
    array = np.asarray(array)
    if canonical_width is None or array.shape[1] == canonical_width:
        return array
    new_h, new_w = canonical_shape(array.shape[0], array.shape[1], canonical_width)
    if is_mask:
        interpolation = cv2.INTER_NEAREST
    else:
        interpolation = cv2.INTER_AREA if canonical_width < array.shape[1] else cv2.INTER_LINEAR
    return cv2.resize(array, (new_w, new_h), interpolation=interpolation)


def load_canonical_gray(path, canonical_width=2048):
    gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise FileNotFoundError(f"Cannot read {path}")
    return to_canonical(gray, canonical_width)


def make_unet():
    return smp.Unet(encoder_name="resnet34", encoder_weights=None, in_channels=1, classes=1)


class FullImageTouchLengthRegressor(nn.Module):
    """Outputs length_mm / fov_mm = mask-based length + a learned correction.

    scalar[:, 0] is length_frac = length_px / image_width = seg_length_mm / fov_mm, so the
    network starts exactly at the mask-based length and only has to learn the residual.
    """

    def __init__(self):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.scalar_mlp = nn.Sequential(nn.Linear(6, 32), nn.ReLU(), nn.Linear(32, 16), nn.ReLU())
        self.head = nn.Sequential(nn.Linear(80, 32), nn.ReLU(), nn.Linear(32, 1))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, image, scalar):
        features = torch.cat((self.cnn(image).flatten(1), self.scalar_mlp(scalar)), dim=1)
        return scalar[:, 0:1] + self.head(features)


def load_weights_strict(model, path):
    state = torch.load(Path(path), map_location="cpu", weights_only=True)
    for key in ("model_state_dict", "state_dict"):
        if isinstance(state, dict) and key in state:
            state = state[key]
            break
    model.load_state_dict(state, strict=True)
    return model


def load_unet_weights(path, device="cpu"):
    return load_weights_strict(make_unet(), path).to(device).eval()


def load_length_regressor(path, device="cpu"):
    return load_weights_strict(FullImageTouchLengthRegressor(), path).to(device).eval()


@torch.no_grad()
def predict_unet_mask(image_path, model, device="cpu", threshold=0.22, canonical_width=2048):
    gray = load_canonical_gray(image_path, canonical_width)
    h, w = gray.shape
    image = np.pad(gray.astype(np.float32) / 255.0,
                   ((0, (-h) % 32), (0, (-w) % 32)), mode="constant")
    model.eval()
    probability = torch.sigmoid(model(torch.from_numpy(image)[None, None].to(device)))
    probability = probability[0, 0, :h, :w].cpu().numpy()
    return dict(raw_image=gray, probability_map=probability,
                binary_mask=(probability > threshold).astype(np.uint8) * 255)


def _morphological_clean(binary, open_len, close_len):
    mask = (np.asarray(binary) > 0).astype(np.uint8) * 255
    opened = cv2.morphologyEx(mask, cv2.MORPH_OPEN,
                            cv2.getStructuringElement(cv2.MORPH_RECT, (open_len, 5)))
    return cv2.morphologyEx(opened, cv2.MORPH_CLOSE,
                           cv2.getStructuringElement(cv2.MORPH_RECT, (close_len, 3)))


def filter_frame_components(mask):
    """Remove entire components that touch the image border."""
    mask = (np.asarray(mask) > 0).astype(np.uint8) * 255
    h, w = mask.shape
    n, component_labels, stats, centers = cv2.connectedComponentsWithStats(
        (mask > 0).astype(np.uint8), connectivity=8)
    rejected = []
    for cid in range(1, n):
        x, y, width, height, area = map(int, stats[cid])
        if x == 0 or y == 0 or x + width == w or y + height == h:
            rejected.append(dict(component_id=cid, x=x, y=y, width=width, height=height,
                                 area=area, center_y=float(centers[cid, 1])))
    filtered = mask.copy()
    filtered[np.isin(component_labels, [r["component_id"] for r in rejected])] = 0
    return filtered, rejected


def mask_stages(binary, open_len=35, close_len=60):
    cleaned = _morphological_clean(binary, open_len, close_len)
    filtered, rejected = filter_frame_components(cleaned)
    return dict(cleaned=cleaned, filtered=filtered, rejected=rejected)


def clean_pred_mask(binary, open_len=35, close_len=60):
    return mask_stages(binary, open_len, close_len)["filtered"]


def extract_touches(binary, min_width_px=50, minimum_area_px=100):
    n, component_map, stats, centers = cv2.connectedComponentsWithStats(
        (np.asarray(binary) > 0).astype(np.uint8), connectivity=8)
    touches = []
    for cid in range(1, n):
        x, y, width, height, area = map(int, stats[cid])
        if area < minimum_area_px or width - 1 < min_width_px:
            continue
        touches.append(dict(component_id=cid, x1=x, x2=x+width-1,
                            band=(y, y+height), y=float(centers[cid, 1]),
                            length_px=float(width-1), area=area))
    touches.sort(key=lambda touch: (touch["y"], touch["x1"]))
    for order, touch in enumerate(touches, 1):
        touch.update(touch_order=order, touch_id=order-1)
    return component_map, touches


def regressor_inputs(gray, full_mask, target_mask, touch, fov_mm, out_h=256, out_w=256):
    h, w = gray.shape
    fov_mm = float(fov_mm)
    if not np.isfinite(fov_mm) or fov_mm <= 0:
        raise ValueError("fov_mm must be finite and positive.")
    if full_mask.shape != gray.shape or target_mask.shape != gray.shape:
        raise ValueError("Masks and grayscale image must have the same full-frame shape.")
    image = cv2.resize(gray.astype(np.float32) / 255.0, (out_w, out_h), interpolation=cv2.INTER_AREA)
    full = cv2.resize((full_mask > 0).astype(np.float32), (out_w, out_h), interpolation=cv2.INTER_NEAREST)
    target = cv2.resize((target_mask > 0).astype(np.float32), (out_w, out_h), interpolation=cv2.INTER_NEAREST)
    length = float(touch["length_px"])
    scalar = np.array([length / w, length * fov_mm / w / MM_FEATURE_SCALE, fov_mm / MM_FEATURE_SCALE,
                       touch["x1"] / w, touch["x2"] / w, touch["y"] / h], dtype=np.float32)
    return np.stack((image, full, target)).astype(np.float32), scalar


@torch.no_grad()
def predict_all_touches_from_mask(raw_image, binary_mask, fov_mm, model, device="cpu",
                                 image_name=None, config=None):
    config = config or PipelineConfig()
    fov_mm = float(fov_mm)
    if not np.isfinite(fov_mm) or fov_mm <= 0:
        raise ValueError("fov_mm must be finite and positive.")
    cleaned = clean_pred_mask(binary_mask, config.open_length, config.close_length)
    component_map, touches = extract_touches(cleaned, config.minimum_width_px, config.minimum_area_px)
    full = np.isin(component_map, [t["component_id"] for t in touches]).astype(np.uint8) * 255
    predictions = []
    model.eval()
    for touch in touches:
        target = (component_map == touch["component_id"]).astype(np.uint8) * 255
        image, scalar = regressor_inputs(raw_image, full, target, touch, fov_mm,
                                         config.reg_out_h, config.reg_out_w)
        output = model(torch.from_numpy(image)[None].to(device),
                       torch.from_numpy(scalar)[None].to(device)).item()
        length_mm = float(output * fov_mm)
        if not np.isfinite(length_mm):
            raise ValueError("Regressor returned a nonfinite length.")
        predictions.append(dict(**touch, image_name=image_name,
                                seg_length_mm=touch["length_px"]*fov_mm/raw_image.shape[1],
                                pred_norm=float(output), pred_length_mm=length_mm,
                                target_touch_mask=target))
    return dict(raw_image=raw_image, clean_mask=full, component_map=component_map,
                predictions=predictions, image_name=image_name)


def load_vision_models(unet_path, reg_path, device="cpu", recipe_path=None):
    config = PipelineConfig()
    if recipe_path is not None:
        recipe = json.loads(Path(recipe_path).read_text())
        if recipe["regression"]["target"] != "length_mm / fov_mm":
            raise ValueError("This loader requires a normalized-length regressor, not a delta model.")
        if list(recipe["regression"].get("scalar_order", [])) != SCALAR_ORDER:
            raise ValueError("The recipe's regressor inputs do not match this module; "
                             "use the module that was exported with the checkpoints.")
        config = PipelineConfig(**recipe["pipeline"])
    return dict(unet_model=load_unet_weights(unet_path, device),
                length_model=load_length_regressor(reg_path, device),
                device=device, config=config, target="normalized_length")


def save_prediction_overlay(result, touch_index, save_path):
    pred = next(p for p in result["predictions"] if p["touch_id"] == touch_index)
    overlay = cv2.cvtColor(result["raw_image"], cv2.COLOR_GRAY2RGB)
    full = result["clean_mask"] > 0
    overlay[full] = (0.5*overlay[full] + 0.5*np.array([255, 0, 0])).astype(np.uint8)
    overlay[pred["target_touch_mask"] > 0] = [0, 255, 0]
    cv2.putText(overlay, f"Lowest detected touch | length={pred['pred_length_mm']:.3f} mm",
                (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2, cv2.LINE_AA)
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(save_path), cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR)):
        raise OSError(f"Cannot write overlay {save_path}")
    return str(save_path)


DETACHED_GAP_FACTOR = 3.0      # a bottom detection this many bar-spacings below the stack ...
DETACHED_LENGTH_FACTOR = 0.6   # ... AND shorter than this fraction of the median bar length is not a cut
DETACHED_MIN_TOUCHES = 4       # need a few bars to know the usual spacing


def drop_detached_bottom_touches(predictions, gap_factor=DETACHED_GAP_FACTOR,
                                 length_factor=DETACHED_LENGTH_FACTOR, min_touches=DETACHED_MIN_TOUCHES):
    """Drop short detections far below the regular stack (reflections, debris near the bottom of the frame).

    The cuts form a regular column of bars. Find the last gap much wider than the usual bar spacing; if
    everything below it is short, it is not the most recent cut. Returns (kept, dropped), top to bottom."""
    ordered = sorted(predictions, key=lambda p: p["y"])
    if len(ordered) < min_touches:
        return ordered, []
    gaps = np.diff([p["y"] for p in ordered])
    spacing = float(np.median(gaps))
    median_length = float(np.median([p["length_px"] for p in ordered]))
    wide = [i for i, g in enumerate(gaps) if g > gap_factor * spacing]
    if not wide:
        return ordered, []
    split = wide[-1] + 1                      # ordered[split:] sits below the last wide gap
    tail = ordered[split:]
    if split >= 3 and all(p["length_px"] < length_factor * median_length for p in tail):
        return ordered[:split], tail
    return ordered, []


def run_ml_on_test_touch_image(image_path, fov_mm, models, threshold=None, overlay_dir=None):
    if is_middle_image(image_path):
        raise ValueError(f"Excluded middle annotation/image: {Path(image_path).name}")
    config = models.get("config", PipelineConfig())
    unet_result = predict_unet_mask(image_path, models["unet_model"], models["device"],
                                   config.prediction_threshold if threshold is None else threshold,
                                   config.canonical_width)
    result = predict_all_touches_from_mask(
        unet_result["raw_image"], unet_result["binary_mask"], fov_mm,
        models["length_model"], models["device"], Path(image_path).stem, config)
    h_img = result["raw_image"].shape[0]
    candidates = [p for p in result["predictions"]
                  if p["band"][1] < h_img - 3 and p["pred_length_mm"] > 0]   # not on the bottom edge, positive
    candidates, detached = drop_detached_bottom_touches(candidates)
    selected = max(candidates, key=lambda p: p["y"], default=None)
    stages = mask_stages(unet_result["binary_mask"], config.open_length, config.close_length)
    eligible_rejected = [item for item in stages["rejected"]
                         if item["area"] >= config.minimum_area_px
                         and item["width"] - 1 >= config.minimum_width_px]
    border_review_required = bool(eligible_rejected) and (
        selected is None or any(item["center_y"] >= selected["y"] for item in eligible_rejected))
    overlay_path = None
    if selected is not None and overlay_dir is not None:
        overlay_path = save_prediction_overlay(
            result, selected["touch_id"], Path(overlay_dir)/(Path(image_path).stem+"_overlay.png"))
    return dict(image_path=str(image_path), fov_mm=float(fov_mm), unet_result=unet_result,
                regressor_result=result, selected_prediction=selected, overlay_path=overlay_path,
                rejected_frame_components=stages["rejected"],
                border_review_required=border_review_required,
                detached_bottom_touches=[dict(touch_id=p["touch_id"], y=p["y"], seg_length_mm=p["seg_length_mm"],
                                              pred_length_mm=p["pred_length_mm"]) for p in detached])


def append_test_touch_prediction_log(path, touch_info, ml_result):
    log_path = Path(path)/"test_touch.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    selected = ml_result["selected_prediction"]
    value = "None" if selected is None else f"{selected['pred_length_mm']:.6f}"
    from datetime import datetime
    prefix = ""
    if log_path.exists() and log_path.stat().st_size:
        with log_path.open("rb") as handle:
            handle.seek(-1, 2)
            if handle.read(1) != b"\n":
                prefix = "\n"
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write(prefix+f"{datetime.now().isoformat(sep=' ', timespec='milliseconds')} - "
                     f"Performed test touch #{int(touch_info['test_touch_index'])} | pred_length_mm={value}\n")
    return log_path
