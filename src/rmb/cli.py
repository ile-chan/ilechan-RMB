import argparse, json
from pathlib import Path
from .data import guide_plan, ingest, read_csv, load_rgb
from .vision import quality


def main():
    p = argparse.ArgumentParser(
        description="RMB offline auxiliary visual analysis research tools"
    )
    sub = p.add_subparsers(dest="command", required=True)
    a = sub.add_parser("plan")
    a.add_argument("--output", required=True)
    a.add_argument("--version", choices=["2015", "all"], default="2015")
    a = sub.add_parser("ingest")
    a.add_argument("--plan", required=True)
    a.add_argument("--root", required=True)
    a = sub.add_parser("audit")
    a.add_argument("--manifest", required=True)
    a.add_argument("--output", required=True)
    a = sub.add_parser("baseline")
    a.add_argument("--manifest", required=True)
    a.add_argument("--output", required=True)
    a = sub.add_parser("infer")
    a.add_argument("--image", required=True)
    a.add_argument("--version", required=True, choices=["1999", "2005", "2015"])
    a.add_argument("--region", default="collar", choices=["collar", "emblem"])
    a.add_argument("--model-dir", required=True)
    a.add_argument("--output", required=True)
    a.add_argument("--device", default="cpu")
    for name in (
        "train-version",
        "build-bank",
        "evaluate-bank",
        "evaluate-version",
        "export",
    ):
        a = sub.add_parser(name)
        a.add_argument("--output", required=True)
        if name != "export":
            a.add_argument("--manifest", required=True)
            a.add_argument("--device", default="cuda")
        if name == "train-version":
            a.add_argument("--epochs", type=int, default=20)
            a.add_argument("--batch", type=int, default=16)
            a.add_argument("--no-pretrained", action="store_true")
        if name == "build-bank":
            a.add_argument("--size", type=int, choices=[224, 384], default=384)
            a.add_argument("--max-bank", type=int, default=2048)
            a.add_argument("--no-pretrained", action="store_true")
        if name in ("evaluate-bank", "export"):
            a.add_argument("--model-dir", required=True)
        if name == "evaluate-version":
            a.add_argument("--checkpoint", required=True)
        if name == "export":
            a.add_argument("--version-checkpoint")
    args = p.parse_args()
    if args.command == "plan":
        result = guide_plan(args.output, version=args.version)
    elif args.command == "ingest":
        result = ingest(args.plan, args.root)
    elif args.command == "audit":
        rows = read_csv(args.manifest)
        result = []
        for row in rows:
            item = {
                "image_id": row["image_id"],
                "note_id": row["note_id"],
                "split": row["split"],
                "kind": row["kind"],
            }
            try:
                item.update(quality(load_rgb(row["file_path"])))
            except Exception as e:
                item.update(passed=False, reasons=[str(e)])
            result.append(item)
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(
            json.dumps(result, ensure_ascii=False, indent=2), "utf8"
        )
        result = {
            "images": len(result),
            "rule_passed": sum(r["passed"] for r in result),
            "note": "Rules provisional; manual quality_label review still required. Transmitted images excluded from reflective banks.",
        }
    elif args.command == "baseline":
        from .baseline import run

        result = run(args.manifest, args.output)
    elif args.command == "infer":
        from .inference import infer

        result = infer(
            args.image,
            args.version,
            args.region,
            args.model_dir,
            args.output,
            args.device,
        )
    else:
        from . import experiments as exp

        if args.command == "train-version":
            result = exp.train_version(
                args.manifest,
                args.output,
                args.epochs,
                args.batch,
                args.device,
                not args.no_pretrained,
            )
        elif args.command == "build-bank":
            result = exp.build_bank(
                args.manifest,
                args.output,
                args.size,
                args.max_bank,
                device=args.device,
                pretrained=not args.no_pretrained,
            )
        elif args.command == "evaluate-bank":
            result = exp.evaluate_bank(
                args.manifest, args.model_dir, args.output, device=args.device
            )
        elif args.command == "evaluate-version":
            result = exp.evaluate_version(
                args.manifest, args.checkpoint, args.output, args.device
            )
        else:
            result = exp.export_bundle(
                args.model_dir, args.output, args.version_checkpoint
            )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
