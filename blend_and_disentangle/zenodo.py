#!/usr/bin/env python3
"""
Download the published data tables from Zenodo.

Record: https://doi.org/10.5281/zenodo.21241135 — one .zip per dataset folder
(`megascale`, `human_subset`, `mcsa`, `cancer`, `human_gof_lof`), each holding
the gzip-compressed CSVs described in data/README.md.

The notebooks rarely need a whole dataset: `cancer_figures.ipynb`, for instance,
needs `cancer/observed_variants.csv.gz` (0.1 MB) but not the 44 MB
`cancer/predictions.csv.gz` next to it in the same archive. `fetch()` therefore
pulls individual members out of the remote zip with HTTP range requests, and
only falls back to downloading the whole archive if the server refuses ranges.

Usage (Python or notebook):

    from blend_and_disentangle.zenodo import fetch
    fetch("cancer", ["observed_variants.csv.gz"])
    fetch("megascale")                    # every file in that dataset

Files already present under `data/<dataset>/` are left untouched, so re-running
a notebook never re-downloads.
"""

from __future__ import annotations

import shutil
import struct
import sys
import urllib.request
import zipfile
import zlib
from pathlib import Path

RECORD_ID = "21241135"
DOI_URL = "https://doi.org/10.5281/zenodo.21241135"

_ZIP_URL = f"https://zenodo.org/api/records/{RECORD_ID}/files/{{dataset}}.zip/content"

# dataset -> {file name: approximate download size in MB}
DATASETS: dict[str, dict[str, float]] = {
    "megascale": {
        "predictions.csv.gz": 16.8,
        "site_table.csv.gz": 0.6,
        "blend_calibration.csv.gz": 0.1,
    },
    "human_subset": {
        "reference_dark_energy.csv.gz": 46.4,
        "gene_index.csv.gz": 0.1,
    },
    "mcsa": {
        "site_scores_all_models.csv.gz": 25.0,
        "functional_sites_auprc_all.csv.gz": 0.1,
    },
    "cancer": {
        "observed_variants.csv.gz": 0.1,
        "predictions.csv.gz": 44.4,
        "gene_index.csv.gz": 0.1,
    },
    "human_gof_lof": {
        "annotated_variants.csv.gz": 67.3,
        "predictions.csv.gz": 274.4,
        "gene_index.csv.gz": 0.1,
    },
}

_CHUNK = 1 << 20  # 1 MB


def default_data_dir() -> Path:
    """The repository's `data/` directory, or `./data` outside a checkout.

    Prefer the package checkout even when `data/` has not been created yet
    (Zenodo fetch creates it on first download).
    """
    repo_root = Path(__file__).resolve().parent.parent
    if (repo_root / "pyproject.toml").is_file():
        return repo_root / "data"
    return Path.cwd() / "data"


# =============================================================================
# Public API
# =============================================================================

def fetch(
    dataset: str,
    files: list[str] | tuple[str, ...] | None = None,
    data_dir: Path | str | None = None,
) -> list[Path]:
    """
    Ensure `files` from `dataset` exist under `data_dir/dataset`, downloading what is missing.

    Args:
        dataset:  One of DATASETS ("megascale", "human_subset", "mcsa", "cancer",
                  "human_gof_lof").
        files:    File names within that dataset; None means all of them.
        data_dir: Destination root (default: the repo's `data/`).

    Returns:
        Paths to the requested files, all of which exist on return.
    """
    if dataset not in DATASETS:
        raise ValueError(f"Unknown dataset {dataset!r}. Choose from: {', '.join(DATASETS)}")

    known = DATASETS[dataset]
    names = list(known) if files is None else list(files)
    unknown = [n for n in names if n not in known]
    if unknown:
        raise ValueError(
            f"{dataset!r} has no file(s) {unknown}. Available: {', '.join(known)}"
        )

    out_dir = Path(data_dir) if data_dir is not None else default_data_dir()
    out_dir = out_dir / dataset
    targets = {n: out_dir / n for n in names}

    missing = [n for n, p in targets.items() if not p.is_file()]
    if not missing:
        print(f"{dataset}: using cached {', '.join(names)}")
        return [targets[n] for n in names]

    out_dir.mkdir(parents=True, exist_ok=True)
    total_mb = sum(known[n] for n in missing)
    size_hint = "<1 MB" if total_mb < 1 else f"~{total_mb:.0f} MB"
    print(f"{dataset}: downloading {', '.join(missing)} ({size_hint}) from Zenodo")

    url = _ZIP_URL.format(dataset=dataset)
    try:
        remote = _RemoteZip(url)
    except _RangeUnsupported as exc:
        print(f"  ranged download unavailable ({exc}); fetching the full {dataset}.zip")
        _download_whole_zip(url, missing, out_dir)
    else:
        for name in missing:
            remote.extract(name, targets[name])

    still_missing = [n for n, p in targets.items() if not p.is_file()]
    if still_missing:
        raise FileNotFoundError(
            f"Could not obtain {still_missing} for dataset {dataset!r}.\n"
            f"Download {dataset}.zip manually from {DOI_URL} and extract it into "
            f"{out_dir} (see data/README.md)."
        )
    print(f"{dataset}: ready in {out_dir}")
    return [targets[n] for n in names]


# =============================================================================
# Ranged access to a remote zip
# =============================================================================

class _RangeUnsupported(RuntimeError):
    """Raised when the server will not serve byte ranges, or the zip needs zip64."""


class _RemoteZip:
    """Minimal read-only zip reader over HTTP range requests (stdlib only)."""

    def __init__(self, url: str):
        self.url, self.size = _resolve(url)
        self.entries = self._read_central_directory()

    # -- zip structures ----------------------------------------------------
    def _read_central_directory(self) -> dict[str, tuple[int, int, int, int]]:
        """Map file name -> (compress_method, compressed_size, uncompressed_size, header_offset)."""
        tail_len = min(self.size, 66_000)  # end-of-central-directory + comment
        tail = _get_range(self.url, self.size - tail_len, self.size - 1)
        eocd = tail.rfind(b"PK\x05\x06")
        if eocd < 0:
            raise _RangeUnsupported("no end-of-central-directory record found")

        count, cd_size, cd_offset = struct.unpack("<HII", tail[eocd + 10 : eocd + 20])
        if 0xFFFF in (count,) or 0xFFFFFFFF in (cd_size, cd_offset):
            raise _RangeUnsupported("zip64 archive")

        tail_start = self.size - tail_len
        if cd_offset >= tail_start:
            cd = tail[cd_offset - tail_start : cd_offset - tail_start + cd_size]
        else:
            cd = _get_range(self.url, cd_offset, cd_offset + cd_size - 1)

        entries: dict[str, tuple[int, int, int, int]] = {}
        pos = 0
        for _ in range(count):
            if cd[pos : pos + 4] != b"PK\x01\x02":
                raise _RangeUnsupported("malformed central directory")
            method, = struct.unpack("<H", cd[pos + 10 : pos + 12])
            csize, usize = struct.unpack("<II", cd[pos + 20 : pos + 28])
            n_len, e_len, c_len = struct.unpack("<HHH", cd[pos + 28 : pos + 34])
            header_offset, = struct.unpack("<I", cd[pos + 42 : pos + 46])
            name = cd[pos + 46 : pos + 46 + n_len].decode("utf-8", "replace")
            entries[name] = (method, csize, usize, header_offset)
            pos += 46 + n_len + e_len + c_len
        return entries

    def _data_offset(self, header_offset: int) -> int:
        """Byte offset of a member's payload, read from its local file header."""
        header = _get_range(self.url, header_offset, header_offset + 29)
        if header[:4] != b"PK\x03\x04":
            raise _RangeUnsupported("malformed local file header")
        n_len, e_len = struct.unpack("<HH", header[26:30])
        return header_offset + 30 + n_len + e_len

    # -- extraction --------------------------------------------------------
    def extract(self, name: str, target: Path) -> None:
        """Download and inflate one member, streaming it to `target`."""
        if name not in self.entries:
            raise FileNotFoundError(
                f"{name!r} is not in the archive (has: {', '.join(self.entries)})"
            )
        method, csize, usize, header_offset = self.entries[name]
        if method not in (0, 8):
            raise _RangeUnsupported(f"unsupported compression method {method}")

        start = self._data_offset(header_offset)
        part = target.with_suffix(target.suffix + ".part")
        decompressor = zlib.decompressobj(-zlib.MAX_WBITS) if method == 8 else None

        print(f"  {name} ({_human_size(csize)})", end="", flush=True)
        written = 0
        milestone = 0
        with open(part, "wb") as out:
            for chunk in _iter_range(self.url, start, start + csize - 1):
                out.write(decompressor.decompress(chunk) if decompressor else chunk)
                written += len(chunk)
                milestone = _progress(written, csize, milestone)
            if decompressor is not None:
                out.write(decompressor.flush())
        print()

        actual = part.stat().st_size
        if actual != usize:
            part.unlink(missing_ok=True)
            raise _RangeUnsupported(
                f"{name}: extracted {actual} bytes, expected {usize}"
            )
        part.replace(target)


# =============================================================================
# HTTP helpers
# =============================================================================

def _resolve(url: str) -> tuple[str, int]:
    """Follow redirects and return (final url, content length); require range support."""
    request = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(request, timeout=60) as response:
        final = response.geturl()
        length = response.headers.get("Content-Length")
        accepts = (response.headers.get("Accept-Ranges") or "").lower()
    if not length:
        raise _RangeUnsupported("server did not report a content length")
    if accepts == "none":
        raise _RangeUnsupported("server does not accept byte ranges")
    return final, int(length)


def _open_range(url: str, start: int, end: int):
    request = urllib.request.Request(url)
    request.add_header("Range", f"bytes={start}-{end}")
    response = urllib.request.urlopen(request, timeout=120)
    if response.status != 206:
        response.close()
        raise _RangeUnsupported("server ignored the Range header")
    return response


def _get_range(url: str, start: int, end: int) -> bytes:
    with _open_range(url, start, end) as response:
        return response.read()


def _iter_range(url: str, start: int, end: int):
    with _open_range(url, start, end) as response:
        while True:
            chunk = response.read(_CHUNK)
            if not chunk:
                return
            yield chunk


def _human_size(n_bytes: int) -> str:
    return f"{n_bytes / 1e6:.1f} MB" if n_bytes >= 1e6 else f"{n_bytes / 1e3:.0f} kB"


def _progress(done: int, total: int, milestone: int = 0, step: int = 10) -> int:
    """Print a percentage every `step` percent; returns the new milestone."""
    if total < 5 * _CHUNK:
        return milestone
    percent = int(100 * done / total)
    if percent >= milestone + step or done >= total:
        print(f" {min(percent, 100)}%", end="", flush=True)
        return percent - percent % step
    return milestone


def _download_whole_zip(url: str, names: list[str], out_dir: Path) -> None:
    """Fallback: download the complete archive, extract `names`, then delete it."""
    zip_path = out_dir / "_zenodo_download.zip"
    try:
        final, size = _resolve_lenient(url)
        with urllib.request.urlopen(urllib.request.Request(final), timeout=300) as response, \
                open(zip_path, "wb") as out:
            done, milestone = 0, 0
            while True:
                chunk = response.read(_CHUNK)
                if not chunk:
                    break
                out.write(chunk)
                done += len(chunk)
                if size:
                    milestone = _progress(done, size, milestone)
        print()
        with zipfile.ZipFile(zip_path) as archive:
            for name in names:
                with archive.open(name) as src, open(out_dir / name, "wb") as dst:
                    shutil.copyfileobj(src, dst)
    finally:
        zip_path.unlink(missing_ok=True)


def _resolve_lenient(url: str) -> tuple[str, int]:
    """Like `_resolve`, but tolerates a missing content length / no range support."""
    request = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(request, timeout=60) as response:
        return response.geturl(), int(response.headers.get("Content-Length") or 0)


# =============================================================================
# Command line
# =============================================================================

def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(
        description=f"Download publication data tables from Zenodo ({DOI_URL})"
    )
    parser.add_argument("dataset", nargs="?", choices=sorted(DATASETS),
                        help="dataset to download (default: all)")
    parser.add_argument("--files", nargs="+", default=None,
                        help="specific file names (default: every file in the dataset)")
    parser.add_argument("--data_dir", default=None,
                        help="destination root (default: the repo's data/)")
    args = parser.parse_args()

    datasets = [args.dataset] if args.dataset else sorted(DATASETS)
    for name in datasets:
        fetch(name, args.files, args.data_dir)


if __name__ == "__main__":
    main()
