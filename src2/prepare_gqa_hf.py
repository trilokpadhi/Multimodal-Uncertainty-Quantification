"""
Prepare a 100-sample GQA subset from HuggingFace lmms-lab/GQA.

Fetches questions/answers from `testdev_balanced_instructions` and images from
`testdev_balanced_images`, then writes them in the format expected by the
existing GQADataset class:

  datasets_/GQA_HF/
    images/{imageId}.jpg       ← one JPEG per unique image
    questions_100.json         ← { question_id: {question, answer, fullAnswer, imageId} }

Usage (requires `datasets` package):
    python src2/prepare_gqa_hf.py
    python src2/prepare_gqa_hf.py --num_samples 100 --seed 42 --output_dir datasets_/GQA_HF
"""

import argparse
import json
import os
import random
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare GQA subset from HuggingFace.")
    parser.add_argument(
        "--num_samples", type=int, default=100,
        help="Number of questions to sample (default: 100)"
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed for reproducibility (default: 42)"
    )
    parser.add_argument(
        "--output_dir",
        default="datasets_/GQA_HF",
        help="Output directory (default: datasets_/GQA_HF)"
    )
    return parser.parse_args()


def load_instructions(num_samples: int, seed: int) -> list[dict]:
    """Sample `num_samples` items from testdev_balanced_instructions."""
    from datasets import load_dataset  # type: ignore

    print(f"Loading testdev_balanced_instructions from HuggingFace...")
    ds = load_dataset(
        "lmms-lab/GQA",
        "testdev_balanced_instructions",
        split="testdev",
    )
    print(f"  Total questions: {len(ds)}")

    random.seed(seed)
    indices = random.sample(range(len(ds)), num_samples)
    samples = [ds[i] for i in sorted(indices)]
    print(f"  Sampled {len(samples)} questions (seed={seed})")
    return samples


def download_images(samples: list[dict], images_dir: Path) -> None:
    """Stream testdev_balanced_images and save the images needed by samples."""
    from datasets import load_dataset  # type: ignore

    needed_ids: set[str] = {s["imageId"] for s in samples}
    print(f"\nFetching {len(needed_ids)} unique images from testdev_balanced_images...")

    images_dir.mkdir(parents=True, exist_ok=True)

    # Skip images already downloaded
    already_have = {p.stem for p in images_dir.glob("*.jpg")}
    remaining = needed_ids - already_have
    if not remaining:
        print("  All images already downloaded. Skipping.")
        return

    ds_images = load_dataset(
        "lmms-lab/GQA",
        "testdev_balanced_images",
        split="testdev",
        streaming=True,
    )

    saved = 0
    for item in ds_images:
        image_id = item["id"]
        if image_id not in remaining:
            continue
        dest = images_dir / f"{image_id}.jpg"
        item["image"].convert("RGB").save(dest, format="JPEG")
        remaining.discard(image_id)
        saved += 1
        print(f"  Saved {image_id}.jpg  ({saved}/{len(needed_ids) - len(already_have)})")
        if not remaining:
            break

    if remaining:
        print(f"  WARNING: Could not find images for: {remaining}")
    print(f"  Done. {saved} images saved to {images_dir}")


def write_questions_json(samples: list[dict], output_path: Path) -> None:
    """Write questions in the format GQADataset expects."""
    questions: dict[str, dict] = {}
    for s in samples:
        questions[s["id"]] = {
            "question": s["question"],
            "answer": s["answer"],
            "fullAnswer": s["fullAnswer"],
            "imageId": s["imageId"],
        }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(questions, f, indent=2)
    print(f"\nWrote {len(questions)} questions to {output_path}")


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)

    samples = load_instructions(args.num_samples, args.seed)
    download_images(samples, output_dir / "images")
    write_questions_json(samples, output_dir / "questions_100.json")

    print("\nDone! Next steps:")
    print(f"  1. Run LLaVA inference:   torchrun --nproc_per_node=NUM_GPUS src2/main_llava.py --config configs/llava_gqa_hf.yaml")
    print(f"  2. Run grounding:         torchrun --nproc_per_node=NUM_GPUS src2/main_grounding.py --config configs/grounding_gqa_hf.yaml")


if __name__ == "__main__":
    main()
