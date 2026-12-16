from __future__ import annotations
import hashlib, json
from pathlib import Path
import cv2, numpy as np, torch
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import confusion_matrix
from .data import read_csv, load_rgb, usable, VERSIONS
from .models import classifier, LocalFeatures, tensor, feature_matrix, nearest_scores
from .vision import quality, align, rectify


def dump(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2), "utf8")


class NoteDataset(Dataset):
    def __init__(self, rows, size=224):
        self.rows = rows
        self.size = size

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        rgb, _ = rectify(load_rgb(r["file_path"]))
        return tensor(rgb, self.size), VERSIONS.index(r["version"])


def whole_inputs(rows):
    accepted = []
    failed = []
    for r in rows:
        rgb = load_rgb(r["file_path"])
        if not quality(rgb)["passed"]:
            failed.append({"image_id": r["image_id"], "reason": "quality"})
            continue
        try:
            rectify(rgb)
        except ValueError as e:
            failed.append({"image_id": r["image_id"], "reason": str(e)})
            continue
        accepted.append(r)
    return accepted, failed


def train_version(manifest, out, epochs=20, batch=16, device="cuda", pretrained=True):
    torch.manual_seed(20261011)
    rows = read_csv(manifest)
    tr = usable(rows, "train", "whole")
    va = usable(rows, "val", "whole")
    tr, trfailed = whole_inputs(tr)
    va, vafailed = whole_inputs(va)
    if set(r["version"] for r in tr) != set(VERSIONS) or set(
        r["version"] for r in va
    ) != set(VERSIONS):
        raise ValueError(
            "Confirmed, reviewed train and validation images required for all versions"
        )
    model = classifier(pretrained).to(device)
    for p in model.features.parameters():
        p.requires_grad = False
    opt = torch.optim.AdamW(model.classifier.parameters(), lr=1e-3, weight_decay=1e-4)
    lossfn = torch.nn.CrossEntropyLoss()
    best = -1.0
    history = []
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for epoch in range(epochs):
        model.train()
        model.features.eval()
        loss_sum = 0.0
        for x, y in DataLoader(
            NoteDataset(tr), batch_size=batch, shuffle=True, num_workers=0
        ):
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = lossfn(model(x), y)
            loss.backward()
            opt.step()
            loss_sum += loss.item() * len(y)
        model.eval()
        pred = []
        labels = []
        with torch.inference_mode():
            for x, y in DataLoader(NoteDataset(va), batch_size=batch, num_workers=0):
                pred.extend(model(x.to(device)).argmax(1).cpu().tolist())
                labels.extend(y.tolist())
        score = float(np.mean(np.array(pred) == labels))
        history.append(
            {
                "epoch": epoch + 1,
                "train_loss": loss_sum / len(tr),
                "validation_accuracy": score,
            }
        )
        if score > best:
            best = score
            torch.save(
                {
                    "state_dict": model.cpu().state_dict(),
                    "versions": list(VERSIONS),
                    "input_size": 224,
                    "pretrained": pretrained,
                },
                out / "version.pt",
            )
            model.to(device)
    dump(
        out / "version_training.json",
        {
            "history": history,
            "train_notes": sorted({r["note_id"] for r in tr}),
            "validation_notes": sorted({r["note_id"] for r in va}),
            "train_input_failures": trfailed,
            "validation_input_failures": vafailed,
            "test_accessed": False,
        },
    )
    return history[-1]


def select_regional_template(training, validation, size, quality_config):
    """Choose a training photograph using development alignment coverage only.

    Validation can select the preprocessing configuration, never add references.
    Test rows are refused here and remain unopened until configuration is frozen.
    """
    if any(r["split"] != "train" for r in training) or any(
        r["split"] != "val" for r in validation
    ):
        raise ValueError("Template selection accepts train/val rows only")
    images = {}
    for row in training + validation:
        rgb = load_rgb(row["file_path"])
        if quality(rgb, quality_config)["passed"]:
            images[row["image_id"]] = cv2.resize(
                rgb, (size, size), interpolation=cv2.INTER_AREA
            )
    seen = set()
    candidates = []
    for row in training:
        if row["image_id"] in images and row["note_id"] not in seen:
            seen.add(row["note_id"])
            candidates.append(row)
    candidates = candidates[:24]
    checks = []
    best, best_rank = None, None
    for index, candidate in enumerate(candidates):
        template = images[candidate["image_id"]]
        counts = {"train": 0, "val": 0}
        validation_notes = set()
        for row in training + validation:
            if row["image_id"] not in images:
                continue
            try:
                align(images[row["image_id"]], template, size)
            except ValueError:
                continue
            counts[row["split"]] += 1
            if row["split"] == "val":
                validation_notes.add(row["note_id"])
        sufficient = counts["val"] >= 5 and len(validation_notes) >= 2
        checks.append({"image_id": candidate["image_id"], **counts,
                       "validation_notes": len(validation_notes), "sufficient": sufficient})
        rank = (sufficient, counts["train"], counts["val"], -index)
        if best_rank is None or rank > best_rank:
            best, best_rank = candidate, rank
    if best is None or not best_rank[0]:
        raise ValueError("No training template aligns >=5 validation images from >=2 notes")
    return images[best["image_id"]], {"selected_image_id": best["image_id"],
        "selection_basis": "train/val alignment coverage; no test rows or anomaly scores",
        "candidate_limit": 24, "candidates": checks}


def build_bank(
    manifest, out, size=384, max_bank=2048, per_image=64, device="cuda", pretrained=True
):
    if size not in (224, 384):
        raise ValueError("Use supported fixed input size 224 or 384")
    torch.manual_seed(20261011)
    rng = np.random.default_rng(20261011)
    rows = read_csv(manifest)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "bundle.json").exists():
        raise FileExistsError(
            "Use a new run directory; do not overwrite a calibrated resource bundle"
        )
    model = LocalFeatures(pretrained).eval().to(device)
    torch.save(model.cpu().state_dict(), out / "features.pt")
    model.to(device)
    cfg = {
        "schema_version": 1,
        "input_size": size,
        "feature_dim": 72,
        "mean": [0.485, 0.456, 0.406],
        "std": [0.229, 0.224, 0.225],
        "score_quantile": 0.99,
        "validation_status": "development",
        "method": "mobilenet-local-nearest-reference",
        "alignment_interpolation": "area",
        "pretrained": pretrained,
        "feature_precision": "float32_tf32_disabled",
        "authenticity_validated": False,
        "banks": {},
        "quality": {
            "blur_min": 60.0,
            "overexposed_max": 0.15,
            "dark_max": 0.45,
            "min_side": 384,
        },
        "seed": 20261011,
    }
    for version in VERSIONS:
        for region in ("collar", "emblem"):
            training = [
                r
                for r in usable(rows, "train", "closeup", region)
                if r["version"] == version
            ]
            validation = [
                r
                for r in usable(rows, "val", "closeup", region)
                if r["version"] == version
            ]
            if not training:
                continue
            template, selection = select_regional_template(
                training, validation, size, cfg["quality"]
            )
            templatesize = template
            key = version + "_" + region
            cv2.imencode(".png", cv2.cvtColor(templatesize, cv2.COLOR_RGB2BGR))[
                1
            ].tofile(out / (key + ".png"))
            chunks = []
            used = []
            failures = []
            for r in training:
                rgb = load_rgb(r["file_path"])
                if not quality(rgb, cfg["quality"])["passed"]:
                    failures.append({"image_id": r["image_id"], "reason": "quality"})
                    continue
                try:
                    rgb, _ = align(rgb, template, size)
                except ValueError as e:
                    failures.append({"image_id": r["image_id"], "reason": str(e)})
                    continue
                matrix, _ = feature_matrix(model, rgb, size, device)
                idx = rng.choice(
                    len(matrix), min(per_image, len(matrix)), replace=False
                )
                chunks.append(matrix[idx])
                used.append(r["note_id"])
            if not chunks:
                raise ValueError(
                    f"No aligned training data for {key}; inspect images/template"
                )
            bank = np.concatenate(chunks)
            if len(bank) > max_bank:
                bank = bank[rng.choice(len(bank), max_bank, replace=False)]
            scores = []
            valnotes = []
            for r in validation:
                rgb = load_rgb(r["file_path"])
                if not quality(rgb, cfg["quality"])["passed"]:
                    continue
                try:
                    rgb, _ = align(rgb, template, size)
                except ValueError:
                    continue
                matrix, _ = feature_matrix(model, rgb, size, device)
                scores.append(float(np.quantile(nearest_scores(matrix, bank), 0.99)))
                valnotes.append(r["note_id"])
            if len(scores) < 5 or len(set(valnotes)) < 2:
                raise ValueError(
                    f"{key}: need >=5 analyzed validation images from >=2 physical notes; do not use test data to calibrate"
                )
            threshold = float(
                np.nextafter(np.float32(np.quantile(scores, 0.95)), np.float32(np.inf))
            )
            np.save(out / (key + ".npy"), bank)
            bank.astype("<f4").tofile(out / (key + ".bin"))
            cfg["banks"][key] = {
                "version": version,
                "region": region,
                "count": len(bank),
                "dimension": bank.shape[1],
                "file": key + ".bin",
                "template": key + ".png",
                "threshold": threshold,
                "training_notes": sorted(set(used)),
                "validation_notes": sorted(set(valnotes)),
                "validation_images": len(scores),
                "validation_attempts": len(validation),
                "training_attempts": len(training),
                "training_images": len(chunks),
                "template_selection": selection,
                "alignment_failures": failures,
            }
    if not cfg["banks"]:
        raise ValueError("No confirmed/reviewed closeup training rows")
    dump(out / "bundle.json", cfg)
    return {
        "banks": list(cfg["banks"]),
        "input_size": size,
        "authenticity_validated": False,
    }


def evaluate_bank(manifest, model_dir, out, split="test", device="cuda"):
    rows = read_csv(manifest)
    model_dir = Path(model_dir)
    cfg = json.loads((model_dir / "bundle.json").read_text("utf8"))
    model = LocalFeatures(False)
    model.load_state_dict(
        torch.load(model_dir / "features.pt", map_location="cpu", weights_only=True)
    )
    model.eval().to(device)
    results = []
    candidates = [
        r
        for r in rows
        if r["split"] == split
        and r["kind"] == "closeup"
        and r["side"] == "front"
        and r["source_confirmed"] == "yes"
    ]
    for r in candidates:
        key = r["version"] + "_" + r["region"]
        item = {
            "image_id": r["image_id"],
            "note_id": r["note_id"],
            "version": r["version"],
            "phone_id": r["phone_id"],
            "status": "cannot_judge",
        }
        if r["quality_label"] != "accept":
            item.update(
                status="quality_insufficient"
                if r["quality_label"] == "reject"
                else "cannot_judge",
                reason="manual_review_" + r["quality_label"],
            )
            results.append(item)
            continue
        if key not in cfg["banks"]:
            item["reason"] = "missing_bank"
            results.append(item)
            continue
        rgb = load_rgb(r["file_path"])
        q = quality(rgb, cfg["quality"])
        if not q["passed"]:
            item.update(status="quality_insufficient", reason=q["reasons"])
            results.append(item)
            continue
        meta = cfg["banks"][key]
        try:
            rgb, _ = align(
                rgb, load_rgb(model_dir / meta["template"]), cfg["input_size"]
            )
        except ValueError as e:
            item["reason"] = str(e)
            results.append(item)
            continue
        matrix, hw = feature_matrix(model, rgb, cfg["input_size"], device)
        score = float(
            np.quantile(
                nearest_scores(matrix, np.load(model_dir / (key + ".npy"))),
                cfg["score_quantile"],
            )
        )
        item.update(
            score=score,
            threshold=meta["threshold"],
            status="suspicious_difference"
            if score >= meta["threshold"]
            else "no_obvious_difference",
        )
        results.append(item)
    analyzed = [r for r in results if "score" in r]
    report = {
        "split": split,
        "attempts": len(results),
        "analyzed": len(analyzed),
        "coverage": len(analyzed) / len(results) if results else None,
        "conditional_genuine_false_alarm_rate": sum(
            r["status"] == "suspicious_difference" for r in analyzed
        )
        / len(analyzed)
        if analyzed
        else None,
        "physical_notes": len({r["note_id"] for r in results}),
        "authenticity_accuracy": None,
        "items": results,
        "note": "Only confirmed genuine images; not counterfeit recall or authenticity accuracy",
    }
    dump(out, report)
    return {k: v for k, v in report.items() if k != "items"}


def evaluate_version(manifest, checkpoint, out, device="cuda"):
    data = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = classifier(False)
    model.load_state_dict(data["state_dict"])
    model.eval().to(device)
    attempted = [
        r
        for r in read_csv(manifest)
        if r["split"] == "test"
        and r["kind"] == "whole"
        and r["side"] == "front"
        and r["source_confirmed"] == "yes"
    ]
    rows, failed = whole_inputs(
        [r for r in attempted if r["quality_label"] == "accept"]
    )
    pred = []
    labels = []
    confidence = []
    confidence_min = 0.8  # Same provisional threshold as exported mobile configuration.
    with torch.inference_mode():
        for x, y in DataLoader(NoteDataset(rows), batch_size=16, num_workers=0):
            probabilities = model(x.to(device)).softmax(1)
            scores, classes = probabilities.max(1)
            pred.extend(classes.cpu().tolist())
            confidence.extend(scores.cpu().tolist())
            labels.extend(y.tolist())
    recognized = [i for i, c in enumerate(confidence) if c >= confidence_min]
    correct = sum(pred[i] == labels[i] for i in recognized)
    accepted_labels = [labels[i] for i in recognized]
    accepted_predictions = [pred[i] for i in recognized]
    result = {
        "recognized_version_accuracy": correct / len(recognized)
        if recognized
        else None,
        "all_attempts_version_accuracy": correct / len(attempted)
        if attempted
        else None,
        "attempts": len(attempted),
        "quality_and_rectification_passed": len(rows),
        "automatically_recognized": len(recognized),
        "low_confidence_refusals": len(rows) - len(recognized),
        "recognition_coverage": len(recognized) / len(attempted) if attempted else None,
        "provisional_confidence_min": confidence_min,
        "input_failures": failed,
        "physical_notes": len({r["note_id"] for r in attempted}),
        "recognized_confusion_matrix": confusion_matrix(
            accepted_labels, accepted_predictions, labels=[0, 1, 2]
        ).tolist(),
        "unknown_rejection_validated": False,
        "authenticity_validated": False,
    }
    dump(out, result)
    return result


def export_bundle(model_dir, out, version_checkpoint=None):
    import onnxruntime as ort

    model_dir = Path(model_dir)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((model_dir / "bundle.json").read_text("utf8"))
    model = LocalFeatures(False)
    model.load_state_dict(
        torch.load(model_dir / "features.pt", map_location="cpu", weights_only=True)
    )
    model.eval()
    size = cfg["input_size"]
    sample = torch.randn(1, 3, size, size)
    torch.onnx.export(
        model,
        sample,
        out / "features.onnx",
        input_names=["image"],
        output_names=["features"],
        opset_version=17,
        dynamo=False,
    )
    session = ort.InferenceSession(
        str(out / "features.onnx"), providers=["CPUExecutionProvider"]
    )
    with torch.inference_mode():
        expected = model(sample).numpy()
    actual = session.run(None, {"image": sample.numpy()})[0]
    error = float(np.max(np.abs(expected - actual)))
    if error > 1e-4:
        raise ValueError(f"ONNX parity failed: {error}")
    import shutil

    for bank in cfg["banks"].values():
        for field in ("file", "template"):
            shutil.copy2(model_dir / bank[field], out / bank[field])
    cfg["feature_onnx"] = "features.onnx"
    cfg["onnx_parity_max_abs_error"] = error
    if version_checkpoint:
        data = torch.load(version_checkpoint, map_location="cpu", weights_only=True)
        v = classifier(False)
        v.load_state_dict(data["state_dict"])
        v.eval()
        vsample = torch.randn(1, 3, 224, 224)
        torch.onnx.export(
            v,
            vsample,
            out / "version.onnx",
            input_names=["image"],
            output_names=["logits"],
            opset_version=17,
            dynamo=False,
        )
        with torch.inference_mode():
            vexpected = v(vsample).numpy()
        vactual = ort.InferenceSession(
            str(out / "version.onnx"), providers=["CPUExecutionProvider"]
        ).run(None, {"image": vsample.numpy()})[0]
        cfg["version_onnx_parity_max_abs_error"] = float(
            np.max(np.abs(vexpected - vactual))
        )
        if cfg["version_onnx_parity_max_abs_error"] > 1e-4:
            raise ValueError("Version ONNX parity failed")
        cfg["version_onnx"] = "version.onnx"
        cfg["version_input_size"] = 224
        cfg["versions"] = list(VERSIONS)
        cfg["version_confidence_min"] = 0.8
        cfg["unknown_rejection_validated"] = False
    cfg["checksums"] = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in out.iterdir()
        if p.is_file() and p.name != "bundle.json"
    }
    dump(out / "bundle.json", cfg)
    return {
        "onnx_parity_max_abs_error": error,
        "resources": len(cfg["checksums"]),
        "authenticity_validated": False,
    }
