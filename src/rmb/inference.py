from pathlib import Path
import json
import cv2, numpy as np, torch
from .data import load_rgb
from .vision import quality, align
from .models import LocalFeatures, feature_matrix, nearest_scores


def infer(image, version, region, model_dir, out, device="cpu"):
    root = Path(model_dir)
    cfg = json.loads((root / "bundle.json").read_text("utf8"))
    rgb = load_rgb(image)
    result = {
        "status": "cannot_judge",
        "version": version,
        "region": region,
        "authenticity_validated": False,
    }
    key = version + "_" + region
    q = quality(rgb, cfg["quality"])
    if not q["passed"]:
        result.update(status="quality_insufficient", reason=q["reasons"])
    elif key not in cfg["banks"]:
        result["reason"] = "missing_bank"
    else:
        meta = cfg["banks"][key]
        try:
            rgb, _ = align(rgb, load_rgb(root / meta["template"]), cfg["input_size"])
        except ValueError as e:
            result["reason"] = str(e)
        else:
            model = LocalFeatures(False)
            model.load_state_dict(
                torch.load(root / "features.pt", map_location="cpu", weights_only=True)
            )
            model.eval().to(device)
            matrix, hw = feature_matrix(model, rgb, cfg["input_size"], device)
            dist = nearest_scores(matrix, np.load(root / (key + ".npy")))
            score = float(np.quantile(dist, cfg["score_quantile"]))
            result.update(
                score=score,
                threshold=meta["threshold"],
                status="suspicious_difference"
                if score >= meta["threshold"]
                else "no_obvious_difference",
            )
            heat = cv2.resize(dist.reshape(hw), (cfg["input_size"], cfg["input_size"]))
            color = cv2.applyColorMap(
                np.uint8(np.clip(heat / max(meta["threshold"], 1e-6) * 180, 0, 255)),
                cv2.COLORMAP_JET,
            )
            overlay = cv2.addWeighted(
                cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), 0.6, color, 0.4, 0
            )
            path = Path(out).with_suffix(".heatmap.png")
            path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imencode(".png", overlay)[1].tofile(path)
            result["aligned_heatmap"] = str(path)
            result["heatmap_coordinates"] = (
                "aligned ROI, not original image coordinates"
            )
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(result, ensure_ascii=False, indent=2), "utf8")
    return result
