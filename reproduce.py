"""Replay the rebuilt-bank evaluation (Table 17) on prepared datasets."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
FOLDERS = dict(vaihingen="Vaihingen", potsdam="Potsdam", loveda="LoveDA",
               openearthmap="OpenEarthMap")


def verify(images, refs):
    names = [r["image"] for r in refs]
    if len(names) != 64 or len(set(names)) != 64:
        raise ValueError("Expected 64 distinct reference images")
    for item in refs:
        path = images / item["image"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != item["sha256"]:
            raise ValueError(f"Reference bytes differ: {path}. Check preprocessing.")
    return names


def run(dataset, args):
    spec = json.loads((ROOT / "configs/references" / f"{dataset}.json").read_text())
    data = args.data_dir.resolve() / FOLDERS[dataset]
    images = data / ("val/images" if dataset == "openearthmap" else "img_dir/val")
    names = verify(images, spec["references"])
    print(f"{dataset}: verified {len(names)} reference images", flush=True)
    if args.check_only:
        return
    work = args.output.resolve() / dataset
    work.mkdir(parents=True, exist_ok=False)
    listing = work / "images.txt"
    listing.write_text("\n".join(names) + "\n", encoding="utf8")
    bank = work / "bank.pt"
    common = ["--paths", str(args.paths.resolve()), "--dataset", dataset]
    subprocess.run([sys.executable, "build_prototypes.py", *common, "--images", str(images),
                    "--image-list", str(listing), "--output", str(bank),
                    "--clusters", str(spec["clusters"]), "--seed-tokens", str(spec["seed_tokens"])],
                   cwd=ROOT, check=True)
    record = json.loads(bank.with_suffix(".json").read_text())
    if record["references"] != spec["references"]:
        raise RuntimeError("Built bank has unexpected references")
    subprocess.run([sys.executable, "eval.py", *common, "--data-root", str(data),
                    "--bank", str(bank), "--work-dir", str(work), "--workers", "2",
                    "--expected-images", str(spec["inputs"])], cwd=ROOT, check=True)
    score = json.loads((work / "metrics.json").read_text())["mIoU"]
    report = dict(dataset=dataset, images=spec["inputs"], measured=score,
                  table17_rebuilt=spec["mIoU"], delta_points=round(score - spec["mIoU"], 4))
    (work / "comparison.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["all", *FOLDERS], default="all")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--paths", type=Path, default=Path("paths.json"))
    parser.add_argument("--output", type=Path, default=Path("work_dirs/table17"))
    parser.add_argument("--check-only", action="store_true", help="Verify reference hashes without CUDA")
    options = parser.parse_args()
    for name in FOLDERS if options.dataset == "all" else [options.dataset]:
        run(name, options)
