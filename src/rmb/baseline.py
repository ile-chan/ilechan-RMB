"""Transparent GLCM/gradient baseline using ONLY normal references."""

from pathlib import Path
import json
import cv2, numpy as np
from .data import read_csv, usable, load_rgb, VERSIONS
from .vision import align, quality


def describe(rgb):
    gray = cv2.cvtColor(cv2.resize(rgb, (384, 384)), cv2.COLOR_RGB2GRAY)
    q = (gray // 8).astype(np.int32)
    features = []
    i, j = np.meshgrid(np.arange(32), np.arange(32), indexing="ij")
    for dy, dx in ((0, 1), (1, 1), (1, 0), (1, -1)):
        y0, y1 = max(0, -dy), min(384, 384 - dy)
        x0, x1 = max(0, -dx), min(384, 384 - dx)
        a = q[y0:y1, x0:x1]
        b = q[y0 + dy : y1 + dy, x0 + dx : x1 + dx]
        p = (
            np.bincount((a * 32 + b).ravel(), minlength=1024)
            .reshape(32, 32)
            .astype(float)
        )
        p += p.T
        p /= p.sum()
        mu_i = (i * p).sum()
        mu_j = (j * p).sum()
        sd_i = np.sqrt(((i - mu_i) ** 2 * p).sum())
        sd_j = np.sqrt(((j - mu_j) ** 2 * p).sum())
        features.extend(
            [
                ((i - j) ** 2 * p).sum() / 31**2,
                (p / (1 + (i - j) ** 2)).sum(),
                (p * p).sum(),
                (((i - mu_i) * (j - mu_j) * p).sum() / max(sd_i * sd_j, 1e-12)),
            ]
        )
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1)
    mag, angle = cv2.cartToPolar(gx, gy)
    hist = np.bincount(
        np.minimum((angle.ravel() / (2 * np.pi) * 8).astype(int), 7),
        weights=mag.ravel(),
        minlength=8,
    )
    hist /= max(hist.sum(), 1e-12)
    return np.array(
        features + hist.tolist() + [float(mag.mean() / 255), float(mag.std() / 255)],
        np.float32,
    )


def run(manifest, out):
    rows = read_csv(manifest)
    report = {
        "method": "glcm-gradient-normal-nearest",
        "authenticity_validated": False,
        "banks": {},
    }
    for year in VERSIONS:
        for region in ("collar", "emblem"):
            tr = [
                r
                for r in usable(rows, "train", "closeup", region)
                if r["version"] == year
            ]
            if not tr:
                continue
            template = load_rgb(tr[0]["file_path"])
            sets = {}
            attempts = {}
            for split in ("train", "val", "test"):
                candidates = [
                    r
                    for r in rows
                    if r["split"] == split
                    and r["version"] == year
                    and r["region"] == region
                    and r["kind"] == "closeup"
                    and r["source_confirmed"] == "yes"
                    and r["side"] == "front"
                ]
                attempts[split] = len(candidates)
                features = []
                notes = []
                fail = []
                for r in candidates:
                    if r["quality_label"] != "accept":
                        fail.append(r["image_id"])
                        continue
                    rgb = load_rgb(r["file_path"])
                    if not quality(rgb)["passed"]:
                        fail.append(r["image_id"])
                        continue
                    try:
                        rgb, _ = align(rgb, template)
                    except ValueError:
                        fail.append(r["image_id"])
                        continue
                    features.append(describe(rgb))
                    notes.append(r["note_id"])
                sets[split] = (np.array(features), notes, fail)
            train = sets["train"][0]
            val, valnotes, _ = sets["val"]
            test, testnotes, fail = sets["test"]
            if len(train) == 0 or len(val) < 5 or len(set(valnotes)) < 2:
                raise ValueError(
                    "Baseline needs >=5 validation images from >=2 independent notes"
                )
            mean = train.mean(0)
            sd = np.maximum(train.std(0), 0.001)
            bank = (train - mean) / sd

            def distances(x):
                return np.sqrt(
                    ((((x - mean) / sd)[:, None, :] - bank[None, :, :]) ** 2).sum(2)
                ).min(1)

            threshold = float(
                np.nextafter(
                    np.float32(np.quantile(distances(val), 0.95)), np.float32(np.inf)
                )
            )
            scores = distances(test) if len(test) else np.array([])
            report["banks"][year + "_" + region] = {
                "threshold": threshold,
                "attempts": attempts["test"],
                "analyzed": len(test),
                "coverage": len(test) / attempts["test"] if attempts["test"] else None,
                "conditional_genuine_false_alarm_rate": float(
                    np.mean(scores >= threshold)
                )
                if len(scores)
                else None,
                "training_notes": sorted(set(sets["train"][1])),
                "validation_notes": sorted(set(valnotes)),
                "test_notes": sorted(set(testnotes)),
                "test_failures": fail,
                "test_scores": scores.tolist(),
            }
    if not report["banks"]:
        raise ValueError("No reviewed normal closeups")
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(report, ensure_ascii=False, indent=2), "utf8")
    return {"banks": list(report["banks"]), "authenticity_validated": False}
