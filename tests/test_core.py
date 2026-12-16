import hashlib

import numpy as np
import pytest
from PIL import Image

from rmb.data import guide_plan, ingest, read_csv, validate, write_csv, load_rgb
from rmb.models import nearest_scores
from rmb.vision import quality


def test_guide_and_physical_split(tmp_path):
    p = tmp_path / "plan.csv"
    result = guide_plan(p)
    rows = read_csv(p)
    assert result["planned_images"] == 1600 and result["notes"] == 40
    assert result["notes_by_split"] == {"train": 24, "val": 8, "test": 8}
    assert all(
        sum(r["note_id"] == n for r in rows) == 40 for n in {r["note_id"] for r in rows}
    )
    assert sum(r["kind"] == "transmitted" for r in rows) == 400
    with pytest.raises(FileExistsError):
        guide_plan(p)
    rows[0]["split"] = "val" if rows[0]["split"] != "val" else "train"
    with pytest.raises(ValueError, match="crosses"):
        validate(rows)


def test_chunked_retrieval_matches_bruteforce():
    rng = np.random.default_rng(2)
    a = rng.normal(size=(19, 7)).astype("float32")
    b = rng.normal(size=(23, 7)).astype("float32")
    expected = np.linalg.norm(a[:, None, :] - b[None, :, :], axis=2).min(1)
    np.testing.assert_allclose(
        nearest_scores(a, b, chunk=4), expected, rtol=1e-5, atol=1e-5
    )


def test_2015_scope_preserves_full_capture_guide(tmp_path):
    from collections import Counter

    p = tmp_path / "2015-plan.csv"
    result = guide_plan(p, version="2015")
    rows = read_csv(p)
    assert result["planned_images"] == 1600 and result["notes"] == 40
    assert result["notes_by_split"] == {"train": 24, "val": 8, "test": 8}
    assert {r["version"] for r in rows} == {"2015"}
    assert Counter(r["kind"] for r in rows) == {"whole": 1000, "transmitted": 400, "closeup": 200}
    assert Counter(r["scene"] for r in rows) == {"1": 480, "2": 320, "3": 200, "4": 400, "5": 200}
    assert all(r["region"] == "collar" for r in rows if r["kind"] == "closeup")
    for note in {r["note_id"] for r in rows}:
        note_rows = [r for r in rows if r["note_id"] == note]
        assert len(note_rows) == 40 and len({r["split"] for r in note_rows}) == 1


def test_unusable_image_not_authenticity_finding():
    q = quality(np.full((400, 400, 3), 255, np.uint8))
    assert not q["passed"] and "overexposed" in q["reasons"]


def test_ingest_preflight_and_original_bytes_preserved(tmp_path):
    plan = tmp_path / "plan.csv"
    guide_plan(plan)
    rows = read_csv(plan)
    selected = [rows[0], next(r for r in rows if r["note_id"] != rows[0]["note_id"])]
    src = tmp_path / "original.jpg"
    Image.fromarray(
        np.random.default_rng(1).integers(0, 256, (32, 32, 3), dtype=np.uint8)
    ).save(src)
    original = src.read_bytes()
    selected[0]["source_path"] = str(src)
    selected[1]["source_path"] = str(src)
    write_csv(plan, selected)
    destination = tmp_path / "imported"
    with pytest.raises(ValueError, match="multiple physical notes"):
        ingest(plan, destination)
    assert not (destination / "raw").exists()
    selected[1]["source_path"] = ""
    write_csv(plan, selected)
    assert ingest(plan, destination)["imported_images"] == 1
    imported = read_csv(destination / "manifest.csv")[0]
    from pathlib import Path

    assert Path(imported["file_path"]).read_bytes() == original
    assert src.read_bytes() == original
    assert imported["sha256"] == hashlib.sha256(original).hexdigest()


def test_phone_jpeg_auxiliary_frame_preserved_and_primary_analyzed(tmp_path):
    from pathlib import Path

    source = tmp_path / "phone.jpg"
    Image.new("RGB", (64, 48), (180, 40, 30)).save(
        source, format="MPO", save_all=True,
        append_images=[Image.new("RGB", (32, 24), (10, 10, 10))],
    )
    with Image.open(source) as im:
        assert im.format == "MPO" and im.n_frames == 2
    original = source.read_bytes()
    plan = tmp_path / "plan.csv"
    guide_plan(plan, version="2015")
    row = read_csv(plan)[0]
    row["source_path"] = str(source)
    write_csv(plan, [row])
    ingest(plan, tmp_path / "imported")
    imported = read_csv(tmp_path / "imported/manifest.csv")[0]
    assert Path(imported["file_path"]).read_bytes() == original
    assert imported["sha256"] == hashlib.sha256(original).hexdigest()
    primary = load_rgb(imported["file_path"])
    assert primary.shape == (48, 64, 3)
    assert primary[..., 0].mean() > 170


def test_template_selection_refuses_held_out_test_rows():
    from rmb.experiments import select_regional_template

    with pytest.raises(ValueError, match="train/val rows only"):
        select_regional_template([{"split": "test"}], [], 384, {})
    with pytest.raises(ValueError, match="train/val rows only"):
        select_regional_template([], [{"split": "test"}], 384, {})
