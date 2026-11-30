"""Download / build a dataset, map labels to 3 classes, and write stratified splits.

Usage:
  python -m src.data.prepare --source memotion7k --download   # needs a Kaggle API token
  python -m src.data.prepare --source memotion7k --raw-dir data/raw/memotion7k
  python -m src.data.prepare --source dummy --n 600           # synthetic memes, for smoke tests

Output (data/processed/): train.csv, val.csv, test.csv, images/, label_map.json, stats.json
CSV schema: id, image_path (relative to the processed dir), text, text_clean, lang, label (0/1/2)
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw
from sklearn.model_selection import train_test_split

from src.data.text_clean import clean, detect_lang

LABELS = ["negative", "neutral", "positive"]
LABEL2ID = {l: i for i, l in enumerate(LABELS)}

# Memotion 1.0 / 7k overall_sentiment -> 3 classes
MEMOTION_MAP = {
    "very_negative": "negative",
    "negative": "negative",
    "neutral": "neutral",
    "positive": "positive",
    "very_positive": "positive",
}

KAGGLE_SLUGS = {"memotion7k": "williamscott701/memotion-dataset-7k"}
MAX_SIDE = 320  # images are stored small; the model resizes to 224


def kaggle_download(slug: str, dest: Path) -> None:
    """Download with the Kaggle CLI, which reads ~/.kaggle/access_token, KAGGLE_API_TOKEN or ~/.kaggle/kaggle.json."""
    import shutil as _sh
    import subprocess
    import sys

    exe = _sh.which("kaggle") or str(Path(sys.executable).parent / "kaggle")
    dest.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {slug} -> {dest}")
    r = subprocess.run([exe, "datasets", "download", "-d", slug, "-p", str(dest), "--unzip"])
    if r.returncode != 0:
        raise SystemExit(
            "Kaggle download failed. Create an API token at https://www.kaggle.com/settings (API section) and save it "
            "to ~/.kaggle/access_token (or legacy ~/.kaggle/kaggle.json), or run `kaggle auth login`."
        )


def _find(root: Path, pattern: str) -> Path:
    hits = sorted(root.rglob(pattern))
    if not hits:
        raise SystemExit(f"Could not find {pattern} under {root}")
    return hits[0]


def _pick(cols: list[str], *candidates: str) -> str | None:
    lower = {c.lower(): c for c in cols}
    for c in candidates:
        if c in lower:
            return lower[c]
    return None


def load_memotion7k(raw_dir: Path) -> pd.DataFrame:
    labels_file = None
    for name in ("labels.csv", "labels.xlsx", "labels_pd_pickle"):
        hits = sorted(raw_dir.rglob(name))
        if hits:
            labels_file = hits[0]
            break
    if labels_file is None:
        raise SystemExit(f"No labels.csv / labels.xlsx under {raw_dir}")
    df = pd.read_excel(labels_file) if labels_file.suffix == ".xlsx" else pd.read_csv(labels_file)
    cols = list(df.columns)
    img_col = _pick(cols, "image_name", "image", "img")
    text_col = _pick(cols, "text_corrected", "text_ocr", "text")
    ocr_col = _pick(cols, "text_ocr")
    sent_col = _pick(cols, "overall_sentiment", "sentiment")
    if not (img_col and text_col and sent_col):
        raise SystemExit(f"Unexpected columns in {labels_file}: {cols}")
    images_dir = _find(raw_dir, "images") if not (raw_dir / "images").exists() else raw_dir / "images"
    text = df[text_col].where(df[text_col].notna(), df[ocr_col] if ocr_col else "")
    out = pd.DataFrame(
        {
            "id": df[img_col].astype(str).str.rsplit(".", n=1).str[0],
            "src_image": df[img_col].astype(str).map(lambda n: images_dir / n),
            "text": text.fillna("").astype(str),
            "label_name": df[sent_col].astype(str).str.strip().str.lower().map(MEMOTION_MAP),
        }
    )
    dropped = out["label_name"].isna().sum()
    if dropped:
        print(f"Dropping {dropped} rows with unknown sentiment labels")
    return out.dropna(subset=["label_name"])


# --- Synthetic data (fictional memes, for smoke tests and CI only) ---------------
_CUES = {
    "positive": (["best day ever yaar", "khushi ho gayi", "mera dost is great", "बहुत अच्छा"], (60, 170, 90)),
    "negative": (["worst day ever", "bekaar hai bhai", "nahi chahiye ye sab", "बहुत बुरा"], (190, 50, 50)),
    "neutral": (["monday again", "kal office hai", "just a normal day", "ठीक है"], (120, 120, 140)),
}


def make_dummy(n: int, seed: int, workdir: Path) -> pd.DataFrame:
    """Each modality carries the true label 70% of the time, so fusion should beat either alone."""
    rng = random.Random(seed)
    workdir.mkdir(parents=True, exist_ok=True)
    rows = []
    for i in range(n):
        label = rng.choice(LABELS)
        text_label = label if rng.random() < 0.7 else rng.choice(LABELS)
        img_label = label if rng.random() < 0.7 else rng.choice(LABELS)
        text = rng.choice(_CUES[text_label][0])
        base = _CUES[img_label][1]
        color = tuple(min(255, max(0, c + rng.randint(-25, 25))) for c in base)
        img = Image.new("RGB", (256, 256), color)
        d = ImageDraw.Draw(img)
        for _ in range(3):
            x, y = rng.randint(0, 200), rng.randint(0, 200)
            d.ellipse([x, y, x + 50, y + 50], fill=tuple(255 - c for c in color))
        d.text((10, 230), text.encode("ascii", "ignore").decode() or "meme", fill=(255, 255, 255))
        p = workdir / f"dummy_{i:05d}.png"
        img.save(p)
        rows.append({"id": f"dummy_{i:05d}", "src_image": p, "text": text, "label_name": label})
    return pd.DataFrame(rows)


def save_image(src: Path, dst: Path) -> bool:
    try:
        with Image.open(src) as im:
            im.seek(0)  # first frame of GIFs
            im = im.convert("RGB")
            im.thumbnail((MAX_SIDE, MAX_SIDE))
            im.save(dst, "JPEG", quality=90)
        return True
    except Exception as e:  # corrupt or missing image
        print(f"  skip {src.name}: {e}")
        return False


def split(df: pd.DataFrame, seed: int) -> dict[str, pd.DataFrame]:
    train, rest = train_test_split(df, test_size=0.30, stratify=df["label"], random_state=seed)
    val, test = train_test_split(rest, test_size=0.50, stratify=rest["label"], random_state=seed)
    return {"train": train, "val": val, "test": test}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["memotion7k", "dummy"], default="memotion7k")
    ap.add_argument("--raw-dir", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=Path("data/processed"))
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--n", type=int, default=600, help="dummy dataset size")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--demojize", action="store_true", help="ablation: emojis -> text")
    ap.add_argument("--transliterate", action="store_true", help="ablation: Hinglish -> Devanagari")
    args = ap.parse_args()

    raw_dir = args.raw_dir or Path("data/raw") / args.source
    if args.source == "dummy":
        df = make_dummy(args.n, args.seed, raw_dir)
    else:
        if args.download:
            kaggle_download(KAGGLE_SLUGS[args.source], raw_dir)
        df = load_memotion7k(raw_dir)

    if args.out.exists():
        shutil.rmtree(args.out)
    img_out = args.out / "images"
    img_out.mkdir(parents=True)
    print(f"Processing {len(df)} samples")
    keep = []
    for row in df.itertuples():
        keep.append(save_image(Path(row.src_image), img_out / f"{row.id}.jpg"))
    df = df[keep].copy()
    df["image_path"] = "images/" + df["id"] + ".jpg"
    df["text_clean"] = df["text"].map(lambda t: clean(t, args.demojize, args.transliterate))
    df["lang"] = df["text_clean"].map(detect_lang)
    df["label"] = df["label_name"].map(LABEL2ID).astype(int)

    cols = ["id", "image_path", "text", "text_clean", "lang", "label"]
    splits = split(df, args.seed)
    stats = {"source": args.source, "seed": args.seed, "total": len(df)}
    for name, part in splits.items():
        part[cols].to_csv(args.out / f"{name}.csv", index=False)
        stats[name] = {LABELS[k]: int(v) for k, v in part["label"].value_counts().sort_index().items()}
    stats["lang"] = df["lang"].value_counts().head(10).to_dict()
    (args.out / "label_map.json").write_text(json.dumps(LABEL2ID, indent=2))
    (args.out / "stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False))
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
