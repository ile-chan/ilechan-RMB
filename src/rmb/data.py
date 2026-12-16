from __future__ import annotations
import csv, hashlib, json, shutil, re
from collections import Counter, defaultdict
from pathlib import Path
from PIL import Image, ImageOps
import numpy as np

VERSIONS = ("1999", "2005", "2015")
FIELDS = [
    "image_id",
    "note_id",
    "version",
    "split",
    "scene",
    "slot",
    "kind",
    "region",
    "side",
    "distance_cm",
    "angle_deg",
    "lighting",
    "background",
    "phone_id",
    "phone_model",
    "capture_pipeline",
    "condition",
    "source_confirmed",
    "source_path",
    "file_path",
    "sha256",
    "parent_image_id",
    "quality_label",
]


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        missing = set(FIELDS) - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Missing columns: {sorted(missing)}")
        rows = list(reader)
    validate(rows)
    return rows


def validate(rows):
    ids = set()
    groups = defaultdict(set)
    versions = defaultdict(set)
    hash_notes = defaultdict(set)
    for r in rows:
        if not r["note_id"] or not r["image_id"]:
            raise ValueError("Empty physical note or image ID")
        if not all(
            re.fullmatch(r"[A-Za-z0-9_-]+", r[k]) for k in ("note_id", "image_id")
        ):
            raise ValueError(
                "IDs must contain only ASCII letters, digits, underscore or hyphen"
            )
        if r["image_id"] in ids:
            raise ValueError(f"Duplicate image_id: {r['image_id']}")
        ids.add(r["image_id"])
        groups[r["note_id"]].add(r["split"])
        versions[r["note_id"]].add(r["version"])
        if r["split"] not in ("train", "val", "test"):
            raise ValueError("Invalid split")
        if r["version"] not in VERSIONS:
            raise ValueError("Invalid version")
        if r["kind"] not in ("whole", "transmitted", "closeup"):
            raise ValueError("Invalid image kind")
        if r["region"] not in ("none", "collar", "emblem"):
            raise ValueError("Invalid region")
        if r["quality_label"] not in ("pending", "accept", "reject", "review"):
            raise ValueError("Invalid manual quality label")
        if r["sha256"]:
            hash_notes[r["sha256"]].add(r["note_id"])
    if any(len(x) != 1 for x in groups.values()):
        raise ValueError("Physical note crosses splits")
    if any(len(x) != 1 for x in versions.values()):
        raise ValueError("Physical note has conflicting versions")
    if any(len(x) > 1 for x in hash_notes.values()):
        raise ValueError("Identical original assigned to different notes")
    by_id = {r["image_id"]: r for r in rows}
    for r in rows:
        parent = r["parent_image_id"]
        if parent and parent not in by_id:
            raise ValueError(f"Missing parent: {parent}")
        if parent and (by_id[parent]["note_id"], by_id[parent]["split"]) != (
            r["note_id"],
            r["split"],
        ):
            raise ValueError("Derivative crosses physical note/split")


def guide_plan(path, seed=20261011, version="all"):
    """40 unique notes, exactly 40 guide slots each. Assign IDs before capture."""
    path = Path(path)
    if path.exists():
        raise FileExistsError("Plan exists; do not silently change frozen splits")
    rng = np.random.default_rng(seed)
    rows = []
    if version not in ("all", "2015"):
        raise ValueError("Use all or 2015 for the collection scope")
    specs = (
        [("2015", 40, 24, 8)]
        if version == "2015"
        else [("1999", 14, 8, 3), ("2005", 13, 8, 3), ("2015", 13, 8, 2)]
    )
    scenes = [
        (
            1,
            "whole",
            "none",
            "daylight",
            [
                (25, 0),
                (25, 15),
                (25, -15),
                (25, 30),
                (25, -30),
                (25, 45),
                (25, -45),
                (15, 0),
                (15, 20),
                (15, -20),
                (40, 0),
                (40, 20),
            ],
        ),
        (
            2,
            "whole",
            "none",
            "lamp",
            [
                (25, 0),
                (25, 15),
                (25, -15),
                (25, 30),
                (25, -30),
                (15, 0),
                (40, 0),
                (25, 0),
            ],
        ),
        (3, "whole", "none", "special", [(25, 0)] * 4 + [(25, 45)]),
        (
            4,
            "transmitted",
            "none",
            "backlight",
            [(20, 0)] * 3 + [(30, 0)] * 4 + [(40, 0)] * 3,
        ),
        (5, "closeup", "collar", "varied", [(0, 0)] * 5),
    ]
    for version, n, nt, nv in specs:
        assignments = np.array(["train"] * nt + ["val"] * nv + ["test"] * (n - nt - nv))
        rng.shuffle(assignments)
        for note, split in enumerate(assignments, 1):
            nid = f"R100-{version}-{note:03d}"
            for scene, kind, region, light, poses in scenes:
                for slot, (distance, angle) in enumerate(poses, 1):
                    r = dict.fromkeys(FIELDS, "")
                    r.update(
                        image_id=f"{nid}-S{scene}-{slot:02d}",
                        note_id=nid,
                        version=version,
                        split=str(split),
                        scene=str(scene),
                        slot=str(slot),
                        kind=kind,
                        region=region,
                        side="front",
                        distance_cm=str(distance) if distance else "",
                        angle_deg=str(angle),
                        lighting=light,
                        background="table",
                        phone_id="P01",
                        phone_model="Huawei Mate 70 Pro",
                        capture_pipeline="system_camera",
                        condition="pending",
                        source_confirmed="pending",
                        quality_label="pending",
                    )
                    if scene == 2 and slot == 8:
                        r["lighting"] = "side_shadow"
                    if scene == 3:
                        r["lighting"] = (
                            "flash"
                            if slot == 1
                            else ("shadow" if slot == 5 else "ambient")
                        )
                        r["background"] = [
                            "table",
                            "handheld",
                            "floor",
                            "clutter",
                            "table",
                        ][slot - 1]
                    rows.append(r)
    validate(rows)
    write_csv(path, rows)
    return {
        "planned_images": len(rows),
        "notes": len({r["note_id"] for r in rows}),
        "notes_by_split": dict(
            Counter({r["note_id"]: r["split"] for r in rows}.values())
        ),
        "seed": seed,
    }


def load_rgb(path):
    with Image.open(path) as im:
        # Phone JPEGs can include an auxiliary HDR image (Pillow reports MPO).
        # Analyze only the primary photograph; preserve the original container.
        im.seek(0)
        return np.asarray(ImageOps.exif_transpose(im).convert("RGB")).copy()


def ingest(plan, root):
    """Preflight ALL rows before copying. No inferred ordering, no original edits."""
    rows = read_csv(plan)
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    ready = []
    digest_notes = defaultdict(set)
    for r in rows:
        if not r["source_path"]:
            continue
        src = Path(r["source_path"]).expanduser().resolve()
        if not src.is_file():
            raise FileNotFoundError(src)
        with Image.open(src) as im:
            if im.format not in ("JPEG", "MPO"):
                raise ValueError(f"Guide requires original JPEG: {src}")
            im.verify()
        sha = hashlib.sha256(src.read_bytes()).hexdigest()
        digest_notes[sha].add(r["note_id"])
        dest = root / "raw" / r["note_id"] / (r["image_id"] + ".jpg")
        if dest.exists() and hashlib.sha256(dest.read_bytes()).hexdigest() != sha:
            raise FileExistsError(dest)
        q = r.copy()
        q["file_path"] = str(dest)
        q["sha256"] = sha
        ready.append((src, dest, q))
    if any(len(n) > 1 for n in digest_notes.values()):
        raise ValueError("Same image assigned to multiple physical notes")
    all_rows = [x[2] for x in ready]
    validate(all_rows)
    for src, dest, _ in ready:
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists():
            shutil.copy2(src, dest)
    write_csv(root / "manifest.csv", all_rows)
    counts = Counter(r["note_id"] for r in all_rows)
    result = {
        "imported_images": len(all_rows),
        "expected_images": len(rows),
        "missing_slots": len(rows) - len(all_rows),
        "images_per_note": dict(counts),
    }
    (root / "ingest_report.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), "utf8"
    )
    return result


def usable(rows, split, kind, region=None):
    return [
        r
        for r in rows
        if r["split"] == split
        and r["kind"] == kind
        and r["side"] == "front"
        and r["source_confirmed"] == "yes"
        and r["quality_label"] == "accept"
        and (region is None or r["region"] == region)
    ]
