"""
process_library.py — Scan ./library, run AI tagging + color extraction +
embedding for every image, and store everything in a SQLite database.

Usage:
    python process_library.py                      # process new images only
    python process_library.py --library ./library  # custom library folder
    python process_library.py --db figgrab.db      # custom database file
    python process_library.py --reprocess-all      # re-run everything

Pipeline per image:
    1. Read sidecar JSON (paper metadata)
    2. Open image with PIL
    3. Extract 5 dominant colors with K-means
    4. Compute CLIP image embedding (512-dim)
    5. Run zero-shot tagging across chart_type / layout / color_tone vocabs
    6. Insert/update papers, images, tags, image_tags rows
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
import sys
import time
from io import BytesIO
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from PIL import Image
from sklearn.cluster import KMeans

# Lazy import open_clip: it's heavy and we want fast --help
import open_clip  # noqa: E402

# ============================================================================
# 1. TAG VOCABULARIES
# Keep these terse and visually distinctive. Each "tag" is a phrase the CLIP
# text encoder will compare against the image. Words that are too abstract
# (e.g. "beautiful") work poorly; concrete visual descriptions work best.
# ============================================================================

CHART_TYPES = [
    "world map", "regional map", "geographic heatmap with country boundaries",
    "scatter plot", "scatter plot with regression line",
    "line chart", "bar chart", "horizontal bar chart", "stacked bar chart",
    "box plot", "violin plot", "ridgeline plot",
    "heatmap matrix",
    "phylogenetic tree", "dendrogram", "circular dendrogram",
    "network diagram with nodes and edges", "chord diagram",
    "sankey flow diagram", "alluvial plot",
    "ordination plot like PCA or NMDS", "biplot with arrows",
    "volcano plot", "manhattan plot",
    "radar chart", "polar plot",
    "pie chart", "donut chart",
    "time series with shaded confidence interval",
    "histogram", "density curve",
    "schematic illustration of a biological process",
    "conceptual diagram with arrows and boxes",
    "photograph of organisms or fieldwork",
    "microscopy image",
]

LAYOUTS = [
    "single panel figure",
    "multi-panel figure with grid layout",
    "two-panel figure side by side",
    "figure with inset zoom panels",
    "flowchart with sequential steps",
    "annotated photograph with text labels",
    "composite figure with maps and charts",
]

COLOR_TONES = [
    "warm color palette with reds and oranges",
    "cool color palette with blues and greens",
    "monochromatic grayscale figure",
    "diverging color scheme red to blue",
    "vibrant saturated colors",
    "muted pastel colors",
    "dark background with bright data",
    "light background with dark data",
    "single hue gradient",
]

# Map each vocab to a category name + a confidence threshold.
# Threshold = minimum cosine similarity for a tag to be kept.
# CLIP scores are typically in [0.15, 0.35] for "this matches" — we tune
# per-category because, e.g., chart_type has clearer visual cues.
TAG_VOCABS = {
    "chart_type": {"tags": CHART_TYPES, "threshold": 0.22, "top_k": 3},
    "layout":     {"tags": LAYOUTS,     "threshold": 0.21, "top_k": 2},
    "color_tone": {"tags": COLOR_TONES, "threshold": 0.20, "top_k": 2},
}


# ============================================================================
# 2. DATABASE SCHEMA
# ============================================================================

SCHEMA = """
CREATE TABLE IF NOT EXISTS papers (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    doi             TEXT UNIQUE,
    title           TEXT,
    first_author    TEXT,
    all_authors     TEXT,           -- JSON array
    journal         TEXT,
    journal_short   TEXT,
    year            INTEGER,
    paper_url       TEXT,
    created_at      TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS images (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    paper_id            INTEGER REFERENCES papers(id),
    file_path           TEXT UNIQUE NOT NULL,    -- relative to library dir
    file_hash           TEXT UNIQUE NOT NULL,    -- sha256 of bytes
    fig_number          INTEGER,
    width               INTEGER,
    height              INTEGER,
    dominant_colors     TEXT,                    -- JSON array of HEX strings
    embedding           BLOB,                    -- numpy float32 (512,)
    source_image_url    TEXT,
    notes               TEXT,
    created_at          TEXT NOT NULL DEFAULT (datetime('now')),
    processed_at        TEXT
);

CREATE TABLE IF NOT EXISTS tags (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    name        TEXT NOT NULL,
    category    TEXT,
    UNIQUE(name, category)
);

CREATE TABLE IF NOT EXISTS image_tags (
    image_id    INTEGER NOT NULL REFERENCES images(id) ON DELETE CASCADE,
    tag_id      INTEGER NOT NULL REFERENCES tags(id) ON DELETE CASCADE,
    confidence  REAL,
    source      TEXT DEFAULT 'ai',           -- 'ai' or 'manual'
    PRIMARY KEY (image_id, tag_id)
);

CREATE INDEX IF NOT EXISTS idx_images_paper ON images(paper_id);
CREATE INDEX IF NOT EXISTS idx_image_tags_image ON image_tags(image_id);
CREATE INDEX IF NOT EXISTS idx_image_tags_tag ON image_tags(tag_id);
"""


def init_db(db_path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path)
    conn.executescript(SCHEMA)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


# ============================================================================
# 3. CLIP MODEL (loaded once, reused)
# ============================================================================

class ClipPipeline:
    """Wraps an open_clip model + tokenizer + cached text embeddings."""

    MODEL_NAME = "ViT-B-32"
    PRETRAINED = "laion2b_s34b_b79k"

    def __init__(self):
        device = "cuda" if torch.cuda.is_available() else (
            "mps" if torch.backends.mps.is_available() else "cpu"
        )
        print(f"  · Loading CLIP ({self.MODEL_NAME}, device={device})...")
        t0 = time.time()
        model, _, preprocess = open_clip.create_model_and_transforms(
            self.MODEL_NAME, pretrained=self.PRETRAINED
        )
        self.tokenizer = open_clip.get_tokenizer(self.MODEL_NAME)
        self.model = model.to(device).eval()
        self.preprocess = preprocess
        self.device = device
        print(f"  · CLIP ready in {time.time() - t0:.1f}s")

        # Pre-encode all tag-vocab text embeddings once
        self.text_features = {}  # category -> (num_tags, 512) tensor, L2-normalized
        for cat, spec in TAG_VOCABS.items():
            self.text_features[cat] = self._encode_texts(spec["tags"])

    @torch.no_grad()
    def _encode_texts(self, texts: list[str]) -> torch.Tensor:
        tokens = self.tokenizer(texts).to(self.device)
        feats = self.model.encode_text(tokens)
        feats = feats / feats.norm(dim=-1, keepdim=True)
        return feats

    @torch.no_grad()
    def encode_image(self, pil_img: Image.Image) -> np.ndarray:
        """Return L2-normalized 512-dim float32 vector."""
        x = self.preprocess(pil_img).unsqueeze(0).to(self.device)
        feats = self.model.encode_image(x)
        feats = feats / feats.norm(dim=-1, keepdim=True)
        return feats.cpu().numpy().astype(np.float32).squeeze(0)

    @torch.no_grad()
    def tag_image(self, image_features_np: np.ndarray) -> dict[str, list[tuple[str, float]]]:
        """Return {category: [(tag, score), ...]} with thresholding + top-k."""
        img_t = torch.from_numpy(image_features_np).to(self.device).unsqueeze(0)
        result: dict[str, list[tuple[str, float]]] = {}
        for cat, spec in TAG_VOCABS.items():
            sims = (img_t @ self.text_features[cat].T).squeeze(0).cpu().numpy()
            # Sort tags by score desc
            ranked = sorted(
                zip(spec["tags"], sims.tolist()),
                key=lambda x: x[1],
                reverse=True,
            )
            kept = [
                (tag, float(score))
                for tag, score in ranked[: spec["top_k"]]
                if score >= spec["threshold"]
            ]
            # Always keep at least one tag per category, even if below threshold,
            # so we never have an "uncategorized" image.
            if not kept and ranked:
                kept = [(ranked[0][0], float(ranked[0][1]))]
            result[cat] = kept
        return result


# ============================================================================
# 4. IMAGE PROCESSING — color extraction
# ============================================================================

def extract_dominant_colors(pil_img: Image.Image, n_colors: int = 5) -> list[str]:
    """Run K-means on a downsampled image; return HEX strings ordered by cluster size."""
    img = pil_img.convert("RGB")
    # Downsample for speed; 100x100 is plenty for color clustering
    img.thumbnail((100, 100))
    arr = np.array(img).reshape(-1, 3).astype(np.float32)

    if len(arr) < n_colors:
        n_colors = max(1, len(arr))

    km = KMeans(n_clusters=n_colors, n_init=4, random_state=0)
    labels = km.fit_predict(arr)
    centers = km.cluster_centers_.astype(int)
    counts = np.bincount(labels, minlength=n_colors)
    # Sort by frequency descending
    order = np.argsort(-counts)
    sorted_centers = centers[order]
    return ["#{:02x}{:02x}{:02x}".format(*c) for c in sorted_centers]


# ============================================================================
# 5. PIPELINE
# ============================================================================

def sha256_of(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def upsert_paper(conn: sqlite3.Connection, meta: dict) -> int | None:
    """Insert or update a paper row; return its id."""
    if not meta.get("doi") and not meta.get("title"):
        # Truly nothing to identify the paper
        return None
    doi = meta.get("doi")
    cursor = conn.cursor()
    if doi:
        row = cursor.execute("SELECT id FROM papers WHERE doi = ?", (doi,)).fetchone()
        if row:
            return row["id"]
    cursor.execute(
        """
        INSERT INTO papers
            (doi, title, first_author, all_authors, journal, journal_short,
             year, paper_url)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            doi,
            meta.get("title"),
            meta.get("first_author"),
            json.dumps(meta.get("all_authors") or [], ensure_ascii=False),
            meta.get("journal"),
            meta.get("journal_short"),
            meta.get("year"),
            meta.get("paper_url"),
        ),
    )
    return cursor.lastrowid


def upsert_tags(
    conn: sqlite3.Connection,
    image_id: int,
    tag_results: dict[str, list[tuple[str, float]]],
) -> None:
    cursor = conn.cursor()
    # Delete only AI-source tags for this image; preserve any manual ones
    cursor.execute(
        "DELETE FROM image_tags WHERE image_id = ? AND source = 'ai'",
        (image_id,),
    )
    for category, tag_list in tag_results.items():
        for tag, score in tag_list:
            # Insert tag if new
            cursor.execute(
                "INSERT OR IGNORE INTO tags (name, category) VALUES (?, ?)",
                (tag, category),
            )
            tag_id = cursor.execute(
                "SELECT id FROM tags WHERE name = ? AND category = ?",
                (tag, category),
            ).fetchone()["id"]
            cursor.execute(
                """
                INSERT OR REPLACE INTO image_tags
                    (image_id, tag_id, confidence, source)
                VALUES (?, ?, ?, 'ai')
                """,
                (image_id, tag_id, score),
            )


def find_image_files(library: Path) -> list[Path]:
    """All images in the library that have a sidecar JSON."""
    out = []
    for ext in (".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff", ".gif"):
        for p in library.glob(f"*{ext}"):
            sidecar = p.with_suffix(p.suffix + ".json")
            if sidecar.exists():
                out.append(p)
    return sorted(out)


def already_processed(conn: sqlite3.Connection, file_hash: str) -> bool:
    row = conn.execute(
        "SELECT processed_at FROM images WHERE file_hash = ?", (file_hash,)
    ).fetchone()
    return bool(row and row["processed_at"])


def process_one(
    conn: sqlite3.Connection,
    clip: ClipPipeline,
    img_path: Path,
    library: Path,
    reprocess: bool = False,
) -> str:
    """Returns: 'new', 'updated', 'skipped', or 'error: ...'"""
    rel_path = str(img_path.relative_to(library))
    sidecar = img_path.with_suffix(img_path.suffix + ".json")

    try:
        meta = json.loads(sidecar.read_text(encoding="utf-8"))
    except Exception as e:
        return f"error: bad JSON sidecar ({e})"

    img_bytes = img_path.read_bytes()
    file_hash = sha256_of(img_bytes)

    if not reprocess and already_processed(conn, file_hash):
        return "skipped"

    try:
        pil_img = Image.open(BytesIO(img_bytes))
        pil_img.load()
    except Exception as e:
        return f"error: cannot open image ({e})"

    # Extract color & embedding
    colors = extract_dominant_colors(pil_img, n_colors=5)
    embedding = clip.encode_image(pil_img.convert("RGB"))
    tags = clip.tag_image(embedding)

    # Upsert paper -> images -> tags
    paper_id = upsert_paper(conn, {
        "doi": meta.get("doi"),
        "title": meta.get("title"),
        "first_author": meta.get("first_author"),
        "all_authors": meta.get("all_authors"),
        "journal": meta.get("journal"),
        "journal_short": meta.get("journal_short"),
        "year": meta.get("year"),
        "paper_url": meta.get("paper_url"),
    })

    cursor = conn.cursor()
    # Try to find existing image row by hash
    existing = cursor.execute(
        "SELECT id FROM images WHERE file_hash = ?", (file_hash,)
    ).fetchone()

    if existing:
        image_id = existing["id"]
        cursor.execute(
            """
            UPDATE images
            SET paper_id = ?, file_path = ?, fig_number = ?,
                width = ?, height = ?,
                dominant_colors = ?, embedding = ?,
                source_image_url = ?,
                processed_at = datetime('now')
            WHERE id = ?
            """,
            (
                paper_id, rel_path, meta.get("fig_number"),
                pil_img.width, pil_img.height,
                json.dumps(colors), embedding.tobytes(),
                meta.get("source_image_url"),
                image_id,
            ),
        )
        status = "updated"
    else:
        cursor.execute(
            """
            INSERT INTO images
                (paper_id, file_path, file_hash, fig_number, width, height,
                 dominant_colors, embedding, source_image_url, processed_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, datetime('now'))
            """,
            (
                paper_id, rel_path, file_hash, meta.get("fig_number"),
                pil_img.width, pil_img.height,
                json.dumps(colors), embedding.tobytes(),
                meta.get("source_image_url"),
            ),
        )
        image_id = cursor.lastrowid
        status = "new"

    upsert_tags(conn, image_id, tags)
    conn.commit()
    return status


def main() -> None:
    p = argparse.ArgumentParser(description="Process library images: tag + color + embedding.")
    p.add_argument("--library", default="library", help="Library directory (default: ./library)")
    p.add_argument("--db", default="figgrab.db", help="SQLite database file (default: ./figgrab.db)")
    p.add_argument("--reprocess-all", action="store_true",
                   help="Re-run pipeline on images that were already processed.")
    args = p.parse_args()

    library = Path(args.library).resolve()
    if not library.is_dir():
        print(f"✗ Library directory not found: {library}", file=sys.stderr)
        sys.exit(1)

    db_path = Path(args.db).resolve()
    print(f"  · Library: {library}")
    print(f"  · Database: {db_path}")

    conn = init_db(db_path)
    images = find_image_files(library)
    print(f"  · Found {len(images)} images with sidecar JSON\n")

    if not images:
        print("Nothing to do. Drop some images + .json files into the library/ folder first.")
        return

    clip = ClipPipeline()
    print()

    counts = {"new": 0, "updated": 0, "skipped": 0, "error": 0}
    for i, img_path in enumerate(images, 1):
        print(f"[{i}/{len(images)}] {img_path.name}")
        t0 = time.time()
        result = process_one(conn, clip, img_path, library, reprocess=args.reprocess_all)
        dt = time.time() - t0
        if result.startswith("error"):
            counts["error"] += 1
            print(f"    ✗ {result}")
        else:
            counts[result] += 1
            print(f"    ✓ {result} ({dt:.1f}s)")

    conn.close()
    print(f"\nDone: {counts['new']} new, {counts['updated']} updated, "
          f"{counts['skipped']} skipped, {counts['error']} errors.")


if __name__ == "__main__":
    main()
