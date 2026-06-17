# Copyright 2026 Torc Robotics, Inc.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
# THE SOFTWARE.

"""
Download the SDSD dataset (PNG version) from Google Drive and prepare it for
training with ``run_chopgrad_training_loop`` from ``common.py``.

The Google Drive folder contains split ZIP archives (.zip + .z01/.z02/…).
This script downloads them, extracts them with 7z, then encodes each pair of
frame directories into an MP4 video.

Output layout
-------------
<out_dir>/
  train/
    input/   *.mp4   (low-light clips)
    target/  *.mp4   (normal-light clips)
  val/
    input/   *.mp4
    target/  *.mp4

Each MP4 corresponds to one SDSD video pair (named <subset>_<pairname>.mp4 so
names are unique across the indoor and outdoor subsets).

Usage
-----
  # Full pipeline (download + extract + encode)
  python download_and_prepare_example_dataset.py --out_dir /path/to/sdsd_prepared

  # Skip download if files are already on disk
  python download_and_prepare_example_dataset.py --out_dir /path/to/sdsd_prepared \\
      --raw_dir /path/to/_raw --skip_download

  # Skip download AND extraction if already extracted
  python download_and_prepare_example_dataset.py --out_dir /path/to/sdsd_prepared \\
      --raw_dir /path/to/_raw --skip_download --skip_extract
"""

import argparse
import math
import os
import random
import subprocess
import tempfile
import time
from pathlib import Path

import gdown
from gdown.exceptions import DownloadError, FileURLRetrievalError

# ------------------------------------------------------------------
# Google Drive file IDs for the PNG subsets only.
# Source folder: https://drive.google.com/drive/folders/1-fQGjzNcyVcBjo_3Us0yM5jDu0CKXXrV
#
# Each subset is stored as a split ZIP archive.  All parts must be present
# before 7z can extract.  Files are downloaded individually (more reliable
# than gdown folder downloads which hit rate limits on large archives).
GDRIVE_PNG_FILES: dict[str, list[tuple[str, str]]] = {
    # dest path relative to raw_dir -> (filename, file_id)
    "indoor/indoor_png": [
        ("indoor.z01", "1NMh1X1hcOVZyiADqlvy56pM5HZMZeFkF"),
        ("indoor.z02", "1yTSMa2a2hEsaw3zMJdn5WwI4RQdvEg8g"),
        ("indoor.z03", "1-skJ0VyNA6NTjyNdc9yT9tmX0JpCnKD1"),
        ("indoor.z04", "1C4IdLyl71P0FJr9eCNh1eWcL1vO2mFWj"),
        ("indoor.z05", "1eFXUzPkJ_BLF40AqgBnDzHT4DToJ3oRN"),
        ("indoor.z06", "1o9l-rAnaUDSd2LMswu3NokppxDu9-iMv"),
        ("indoor.z07", "11O9ner66ICXx0NpNs6Dsk46z68GYgeQ7"),
        ("indoor.z08", "1E8Gu8D10pPYQo7RaD6pCYK2KtPeHIlzL"),
        ("indoor.zip", "1HJUFO-Lr-ewX5WbUfQczkAg15GxnrAm6"),
    ],
    "outdoor/outdoor_png": [
        ("outdoor.z01", "168vY1MsH9bN7qQnzzUDZrrE8VQfzq8jd"),
        ("outdoor.z02", "1SVZDk4G_vidf0EH3s_7nZ6JwezOdNH1n"),
        ("outdoor.z03", "1mMGpqiMLx9xu8fbMbPch10QkqbWP5kJB"),
        ("outdoor.z04", "1Dbu_WLkxbEVe35LlJuNHOqxQM9n8Uy9Z"),
        ("outdoor.z05", "13KuVId1I16DErFIGr5Nb5kaQq9SiwQnl"),
        ("outdoor.z06", "1FlsddwEsfQr0dnQZJFcY9asywAX5BvR6"),
        ("outdoor.z07", "1FIQZgZU0hqrkttb-Q0p6x7FC9JPJRFCZ"),
        ("outdoor.z08", "12SVC2g4H1IshykuoUnurOlb8z7lfxLfJ"),
        ("outdoor.z09", "1jewI2WjmKeXJgwEfSYnc4G0Qgz0Z9vPj"),
        ("outdoor.z10", "1FU8S_Y9kgazDQITl5Aq1iUb7P4_HuDKg"),
        ("outdoor.z11", "18_A1ANA12mWY2YdS8BBqcOZsE3Pr9J8C"),
        ("outdoor.z12", "1Jh5qG2GAdpn9f6AzXh7vm9D9Bc7LGqoe"),
        ("outdoor.z13", "13WFjC0JLl-sLkGdZJAwFQhZDInpHbDnq"),
        ("outdoor.z14", "1FaqZfh3sTP7OZIe-AdSIz80eYz3aCoS9"),
        ("outdoor.z15", "10kRWRWBpfM8Y6Ze5sIr-etL8QQxL-BhC"),
        ("outdoor.z16", "1nnqMpfNiC1CzeQhqCMmzMZ8TMY6F7tu8"),
        ("outdoor.z17", "10-2UpL42NmP7IMr6YS3OUWCfKbirAFdA"),
        ("outdoor.z18", "1YOyL5HzqaRQeYMPG38iC7hjJgbTOc-lN"),
        ("outdoor.z19", "1XvlkJi6nmtQ3lJ59ma-NzzecPPER9lJt"),
        ("outdoor.zip", "1E2hUkYzit-sL2c5kG69MgaZy4a-OJrbz"),
    ],
}

# After extraction each archive produces a subdirectory inside the *_png
# folder containing input/ (low-light) and GT/ (normal-light) subdirs.
# Maps <archive subfolder name> -> (extracted_subdir_name, lq_split, gt_split)
SUBSET_DIRS = {
    "indoor_png":  ("indoor",  "input", "GT"),
    "outdoor_png": ("outdoor", "input", "GT"),
}

VAL_FRACTION = 0.05
RANDOM_SEED = 42
FPS = 30

# Google Drive rate-limit retry settings
MAX_DOWNLOAD_RETRIES = 12
INITIAL_RETRY_DELAY_SEC = 30
MAX_RETRY_DELAY_SEC = 900  # 15 minutes
RETRY_BACKOFF = 1.5
INTER_FILE_DELAY_SEC = 5
# ------------------------------------------------------------------


def _min_expected_bytes(filename: str) -> int:
    """Minimum plausible size for a split-archive part (guards against HTML error pages)."""
    if filename.endswith(".zip"):
        return 1 * 1024 * 1024  # 1 MiB
    # .z01, .z02, …
    return 10 * 1024 * 1024  # 10 MiB


def _looks_like_gdrive_error_page(path: Path) -> bool:
    """True if *path* looks like a Google Drive HTML/quota error instead of a binary archive."""
    if not path.exists():
        return True
    with path.open("rb") as f:
        head = f.read(8192)
    lower = head.lower().lstrip()
    if lower.startswith(b"<!doctype") or lower.startswith(b"<html"):
        return True
    text_markers = (
        b"too many users",
        b"download quota",
        b"quota exceeded",
        b"uc-error",
        b"cannot retrieve the public link",
    )
    return any(marker in lower for marker in text_markers)


def _is_valid_archive_file(path: Path, filename: str) -> bool:
    if not path.is_file():
        return False
    if path.stat().st_size < _min_expected_bytes(filename):
        return False
    return not _looks_like_gdrive_error_page(path)


def _is_retryable_gdrive_error(exc: BaseException) -> bool:
    msg = str(exc).lower()
    retry_markers = (
        "too many users",
        "cannot retrieve",
        "quota",
        "download quota",
        "had many accesses",
        "rate limit",
    )
    return isinstance(exc, (FileURLRetrievalError, DownloadError)) and any(
        m in msg for m in retry_markers
    )


def _remove_invalid_file(path: Path) -> None:
    if path.exists() and not _is_valid_archive_file(path, path.name):
        print(f"  Removing invalid/incomplete file: {path}")
        path.unlink()


def _download_one_file(file_id: str, dest_path: Path, filename: str) -> None:
    """Download a single Drive file with exponential backoff on rate limits."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    delay = INITIAL_RETRY_DELAY_SEC

    for attempt in range(1, MAX_DOWNLOAD_RETRIES + 1):
        _remove_invalid_file(dest_path)
        try:
            gdown.download(id=file_id, output=str(dest_path), quiet=False)
        except (FileURLRetrievalError, DownloadError) as exc:
            _remove_invalid_file(dest_path)
            if not _is_retryable_gdrive_error(exc) or attempt == MAX_DOWNLOAD_RETRIES:
                raise
            print(
                f"  Rate-limited ({exc}); retry {attempt}/{MAX_DOWNLOAD_RETRIES} "
                f"in {delay:.0f}s …"
            )
            time.sleep(delay)
            delay = min(delay * RETRY_BACKOFF, MAX_RETRY_DELAY_SEC)
            continue

        if _is_valid_archive_file(dest_path, filename):
            return

        _remove_invalid_file(dest_path)
        if attempt == MAX_DOWNLOAD_RETRIES:
            raise RuntimeError(
                f"Downloaded {dest_path.name} but file looks invalid "
                f"(too small or Google Drive error page)."
            )
        print(
            f"  Invalid download for {filename}; retry {attempt}/{MAX_DOWNLOAD_RETRIES} "
            f"in {delay:.0f}s …"
        )
        time.sleep(delay)
        delay = min(delay * RETRY_BACKOFF, MAX_RETRY_DELAY_SEC)

    raise RuntimeError(f"Failed to download {filename} after {MAX_DOWNLOAD_RETRIES} attempts.")


def list_missing_or_invalid_downloads(raw_dir: Path) -> list[str]:
    """Return relative paths of expected archive parts that are missing or invalid."""
    missing: list[str] = []
    for rel_dir, parts in GDRIVE_PNG_FILES.items():
        dest_dir = raw_dir / rel_dir
        for filename, _file_id in parts:
            dest_path = dest_dir / filename
            if not _is_valid_archive_file(dest_path, filename):
                missing.append(f"{rel_dir}/{filename}")
    return missing


def verify_downloads_complete(raw_dir: Path) -> None:
    """Raise if any expected archive part is missing or looks like a failed Drive download."""
    missing = list_missing_or_invalid_downloads(raw_dir)
    if missing:
        raise RuntimeError(
            "Not all SDSD archive parts are present and valid. "
            "Re-run the script (downloads resume automatically) or wait for Google Drive "
            "rate limits to clear.\n"
            "Missing or invalid:\n" + "\n".join(f"  {f}" for f in missing)
        )


def _split_zip_parts(zip_path: Path) -> list[Path]:
    """Return the .zip and all sibling .zNN parts required for 7z extraction."""
    stem = zip_path.stem  # e.g. indoor
    parent = zip_path.parent
    parts = [zip_path]
    for sibling in sorted(parent.glob(f"{stem}.z*")):
        if sibling != zip_path:
            parts.append(sibling)
    return parts


def download_sdsd_png(raw_dir: Path) -> None:
    """Download the SDSD PNG split-zip archives from Google Drive into raw_dir.

    Files are downloaded individually (folder downloads hit rate limits on
    large archives).  Valid files already on disk are skipped; invalid or
    partial files are re-fetched.  Raises if any part is still missing after
    retries.
    """
    raw_dir.mkdir(parents=True, exist_ok=True)
    for rel_dir, parts in GDRIVE_PNG_FILES.items():
        dest_dir = raw_dir / rel_dir
        dest_dir.mkdir(parents=True, exist_ok=True)
        for filename, file_id in parts:
            dest_path = dest_dir / filename
            if _is_valid_archive_file(dest_path, filename):
                print(f"  Already downloaded: {dest_path.relative_to(raw_dir)}")
                continue
            print(f"  Downloading {filename} …")
            _download_one_file(file_id, dest_path, filename)
            time.sleep(INTER_FILE_DELAY_SEC)

    verify_downloads_complete(raw_dir)
    print("All archive parts downloaded and verified.")


def extract_archives(raw_dir: Path) -> None:
    """Find split ZIP archives (*_png/**.zip) and extract them with 7z.

    Extraction is skipped for any archive whose sibling extracted directory
    already exists (idempotent).  Requires p7zip-full (7z on PATH).
    """
    for subfolder_name, (extracted_name, _, _) in SUBSET_DIRS.items():
        # gdown nests: raw_dir/<subset>/indoor_png/indoor.zip
        candidates = list(raw_dir.rglob(f"{subfolder_name}/*.zip"))
        if not candidates:
            print(f"WARNING: no .zip found for {subfolder_name}, skipping extract.")
            continue

        zip_path = candidates[0]
        extract_dir = zip_path.parent / extracted_name

        if extract_dir.exists():
            print(f"Already extracted: {extract_dir} — skipping.")
            continue

        archive_parts = _split_zip_parts(zip_path)
        invalid_parts = [
            p for p in archive_parts
            if not _is_valid_archive_file(p, p.name)
        ]
        if invalid_parts:
            names = ", ".join(p.name for p in invalid_parts)
            raise RuntimeError(
                f"Cannot extract {zip_path}: missing or invalid split-archive "
                f"part(s): {names}. Re-run without --skip_download or fix files under "
                f"{zip_path.parent}."
            )

        print(f"Extracting {zip_path} → {zip_path.parent}/")
        result = subprocess.run(
            ["7z", "x", str(zip_path), f"-o{zip_path.parent}", "-y"],
            capture_output=True, text=True,
        )
        if result.returncode != 0:
            raise RuntimeError(f"7z extraction failed for {zip_path}:\n{result.stderr}")
        print(f"  Done extracting {subfolder_name}.")


def find_pair_dirs(subset_root: Path, split: str) -> list[Path]:
    """Return sorted list of per-pair frame directories under subset_root/split."""
    split_root = subset_root / split
    if not split_root.exists():
        raise FileNotFoundError(f"Expected directory not found: {split_root}")
    pair_dirs = sorted(p for p in split_root.iterdir() if p.is_dir())
    if not pair_dirs:
        raise RuntimeError(f"No pair subdirectories found in {split_root}")
    return pair_dirs


def frames_to_mp4(frame_dir: Path, out_path: Path, fps: int = FPS) -> None:
    """Encode a directory of PNG frames (sorted lexicographically) into an MP4.

    Skips encoding if the output file already exists.
    """
    if out_path.exists():
        return

    out_path.parent.mkdir(parents=True, exist_ok=True)

    frames = sorted(frame_dir.glob("*.png"))
    if not frames:
        raise RuntimeError(f"No PNG frames found in {frame_dir}")

    # Write a temporary concat list so ffmpeg gets frames in the right order
    # regardless of filename pattern.
    with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
        list_path = f.name
        for frame in frames:
            f.write(f"file '{frame.resolve()}'\n")
            f.write(f"duration {1/fps}\n")
        # ffmpeg concat demuxer needs a final entry without duration
        f.write(f"file '{frames[-1].resolve()}'\n")

    cmd = [
        "ffmpeg", "-y",
        "-f", "concat", "-safe", "0",
        "-i", list_path,
        "-c:v", "libx264",
        "-crf", "18",          # near-lossless
        "-preset", "fast",
        "-pix_fmt", "yuv420p",
        str(out_path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    os.unlink(list_path)

    if result.returncode != 0:
        raise RuntimeError(
            f"ffmpeg failed for {frame_dir}:\n{result.stderr}"
        )


def prepare_dataset(raw_dir: Path, out_dir: Path) -> None:
    """Convert all SDSD PNG pairs to MP4s and lay them out for ``run_chopgrad_training_loop``."""

    # Collect (subset_tag, lq_pair_dir, gt_pair_dir) for every pair
    all_pairs: list[tuple[str, Path, Path]] = []

    for subfolder, (subset_name, lq_split, gt_split) in SUBSET_DIRS.items():
        subfolder_path = raw_dir / subfolder
        if not subfolder_path.exists():
            # Try one level deeper in case gdown nested the folder
            candidates = list(raw_dir.rglob(subfolder))
            if not candidates:
                print(f"WARNING: {subfolder} not found under {raw_dir}, skipping.")
                continue
            subfolder_path = candidates[0]

        subset_root = subfolder_path / subset_name
        if not subset_root.exists():
            # Some downloads place files directly inside the subfolder
            subset_root = subfolder_path

        try:
            lq_pairs = find_pair_dirs(subset_root, lq_split)
            gt_pairs = find_pair_dirs(subset_root, gt_split)
        except FileNotFoundError as exc:
            print(f"WARNING: {exc} — skipping {subfolder} (not yet downloaded/extracted?).")
            continue

        if len(lq_pairs) != len(gt_pairs):
            raise RuntimeError(
                f"Mismatched pair counts in {subfolder}: "
                f"{len(lq_pairs)} input vs {len(gt_pairs)} GT"
            )

        for lq_dir, gt_dir in zip(lq_pairs, gt_pairs):
            if lq_dir.name != gt_dir.name:
                raise RuntimeError(
                    f"Pair name mismatch: LQ={lq_dir.name}, GT={gt_dir.name}"
                )
            tag = f"{subset_name}_{lq_dir.name}"
            all_pairs.append((tag, lq_dir, gt_dir))

    if not all_pairs:
        raise RuntimeError("No pairs found. Check that the download completed.")

    print(f"Found {len(all_pairs)} video pairs total.")

    # Reproducible shuffle then split
    rng = random.Random(RANDOM_SEED)
    shuffled = all_pairs[:]
    rng.shuffle(shuffled)

    n_val = max(1, math.ceil(len(shuffled) * VAL_FRACTION))
    val_pairs  = shuffled[:n_val]
    train_pairs = shuffled[n_val:]

    print(f"Split: {len(train_pairs)} train, {len(val_pairs)} val")

    def encode_split(pairs: list, split_name: str) -> None:
        input_dir = out_dir / split_name / "input"
        target_dir_out = out_dir / split_name / "target"
        input_dir.mkdir(parents=True, exist_ok=True)
        target_dir_out.mkdir(parents=True, exist_ok=True)

        for i, (tag, lq_dir, gt_dir) in enumerate(pairs, 1):
            print(f"  [{split_name}] {i}/{len(pairs)}: {tag}")
            frames_to_mp4(lq_dir, input_dir / f"{tag}.mp4")
            frames_to_mp4(gt_dir, target_dir_out / f"{tag}.mp4")

    print("\nEncoding train split...")
    encode_split(train_pairs, "train")

    print("\nEncoding val split...")
    encode_split(val_pairs, "val")

    print(f"\nDone. Dataset ready at {out_dir}")
    print(f"  Train: {out_dir / 'train'} (input/ + target/)")
    print(f"  Val:   {out_dir / 'val'} (input/ + target/)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--out_dir",
        type=Path,
        default=Path("sdsd_prepared"),
        help="Where to write the final train/val directories (default: ./sdsd_prepared)",
    )
    parser.add_argument(
        "--raw_dir",
        type=Path,
        default=None,
        help="If you already downloaded the raw SDSD data, point here to skip the download step.",
    )
    parser.add_argument(
        "--skip_download",
        action="store_true",
        help="Skip downloading (--raw_dir must point to an existing download).",
    )
    parser.add_argument(
        "--skip_extract",
        action="store_true",
        help="Skip ZIP extraction (archives must already be extracted under --raw_dir).",
    )
    args = parser.parse_args()

    raw_dir: Path = args.raw_dir or (args.out_dir / "_raw")

    if not args.skip_download:
        download_sdsd_png(raw_dir)
    else:
        if not raw_dir.exists():
            parser.error(f"--skip_download set but --raw_dir {raw_dir} does not exist.")

    if not args.skip_extract:
        verify_downloads_complete(raw_dir)
        extract_archives(raw_dir)

    prepare_dataset(raw_dir, args.out_dir)


if __name__ == "__main__":
    main()
