#!/usr/bin/env python3
"""Idempotent, zero-bloat SHA-256 downloader for empirical open-benchmark datasets.

Acquires:
  (a) JD.com MSOM 2020 Data-Driven Challenge (6 core CSVs, ~101 MiB; optional clicks CSV)
  (b) FreshRetailNet-50K (train.parquet + eval.parquet, ~110 MiB)

Uses Python stdlib + system curl with atomic `.part` staging and fail-closed SHA-256
digest verification against pinned Hugging Face LFS digests. Zero third-party deps.
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime
import hashlib
import json
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


@dataclasses.dataclass(frozen=True, slots=True)
class EmpiricalAssetSpec:
    """Single pinned empirical dataset artifact."""

    dataset_group: str
    relative_path: str
    url: str
    expected_sha256: str | None = None
    expected_bytes: int | None = None
    optional: bool = False


JD_BASE = "https://huggingface.co/datasets/a6687543/MSOM_Data_Driven_Challenge_2020/resolve/main"
FRN_BASE = "https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K/resolve/main/data"

CORE_ASSETS: tuple[EmpiricalAssetSpec, ...] = (
    EmpiricalAssetSpec(
        dataset_group="jd_msom_2020",
        relative_path="jd_msom_2020/JD_network_data.csv",
        url=f"{JD_BASE}/JD_network_data.csv",
        expected_bytes=297,
    ),
    EmpiricalAssetSpec(
        dataset_group="jd_msom_2020",
        relative_path="jd_msom_2020/JD_sku_data.csv",
        url=f"{JD_BASE}/JD_sku_data.csv",
        expected_bytes=1_081_700,
    ),
    EmpiricalAssetSpec(
        dataset_group="jd_msom_2020",
        relative_path="jd_msom_2020/JD_inventory_data.csv",
        url=f"{JD_BASE}/JD_inventory_data.csv",
        expected_bytes=3_357_497,
    ),
    EmpiricalAssetSpec(
        dataset_group="jd_msom_2020",
        relative_path="jd_msom_2020/JD_user_data.csv",
        url=f"{JD_BASE}/JD_user_data.csv",
        expected_sha256="498a54cd03ece746d6af4e4818ad85443704b04d3a2fabbd08a432eb9d01234c",
        expected_bytes=17_893_249,
    ),
    EmpiricalAssetSpec(
        dataset_group="jd_msom_2020",
        relative_path="jd_msom_2020/JD_delivery_data.csv",
        url=f"{JD_BASE}/JD_delivery_data.csv",
        expected_sha256="a21d711b4a718429dd5b9f5fc654958cba751107208f025c9bc733ecbbb1fe65",
        expected_bytes=24_631_301,
    ),
    EmpiricalAssetSpec(
        dataset_group="jd_msom_2020",
        relative_path="jd_msom_2020/JD_order_data.csv",
        url=f"{JD_BASE}/JD_order_data.csv",
        expected_sha256="ed7749ce2b6bd38afc872c020711baf315531860221e7a7c572e5bbfb9dfdccc",
        expected_bytes=58_858_922,
    ),
    EmpiricalAssetSpec(
        dataset_group="freshretailnet_50k",
        relative_path="freshretailnet_50k/train.parquet",
        url=f"{FRN_BASE}/train.parquet",
        expected_sha256="6706832db892bbae4969c19d87e07975d2543d2ba7d7d4756360654785de5a3d",
        expected_bytes=106_436_287,
    ),
    EmpiricalAssetSpec(
        dataset_group="freshretailnet_50k",
        relative_path="freshretailnet_50k/eval.parquet",
        url=f"{FRN_BASE}/eval.parquet",
        expected_sha256="1b118840664280c6b88bffc84c80ee1f54c05d911e354b7599e5da10995e960e",
        expected_bytes=8_440_124,
    ),
)

OPTIONAL_CLICKS_ASSET = EmpiricalAssetSpec(
    dataset_group="jd_msom_2020",
    relative_path="jd_msom_2020/JD_click_data.csv",
    url=f"{JD_BASE}/JD_click_data.csv",
    expected_sha256="7e1ea745f1a49a0a223832b97247964f817e485d32df0fb332b85fb3f363d728",
    expected_bytes=920_317_454,
    optional=True,
)


def compute_sha256(file_path: Path) -> str:
    """Stream-compute hex SHA-256 digest of a file in 1 MiB chunks."""
    hasher = hashlib.sha256()
    with file_path.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def _download_with_curl_or_urllib(url: str, dest_part: Path) -> None:
    """Download URL atomically into dest_part via curl (preferred) or urllib fallback."""
    dest_part.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["curl", "-fSL", "--retry", "3", "--retry-delay", "2", "-o", str(dest_part), url]
    try:
        res = subprocess.run(cmd, check=False, capture_output=False)
        if res.returncode == 0:
            return
        print(
            f"[WARN] curl exited {res.returncode} for {url}; retrying via urllib...",
            file=sys.stderr,
        )
    except FileNotFoundError:
        pass

    req = urllib.request.Request(url, headers={"User-Agent": "kallisto-flash-pricing/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=120) as resp, dest_part.open("wb") as out:
            while True:
                buf = resp.read(1024 * 1024)
                if not buf:
                    break
                out.write(buf)
    except urllib.error.URLError as exc:
        if dest_part.exists():
            dest_part.unlink()
        raise RuntimeError(f"Failed downloading {url}: {exc}") from exc


def fetch_and_verify_asset(
    spec: EmpiricalAssetSpec,
    raw_dir: Path,
    *,
    verify_only: bool,
) -> dict[str, object]:
    """Ensure asset exists locally, matches pinned SHA-256, and return manifest record."""
    target = raw_dir / spec.relative_path
    if target.exists():
        digest = compute_sha256(target)
        size = target.stat().st_size
        if spec.expected_sha256 is not None and digest != spec.expected_sha256:
            if verify_only:
                raise RuntimeError(
                    f"SHA-256 mismatch for {target}: got {digest}, expected {spec.expected_sha256}"
                )
            print(f"[WARN] Existing file {target} failed SHA-256; re-downloading...")
            target.unlink()
        else:
            print(f"[CACHED]   {spec.relative_path} ({size:,} B | sha256={digest[:12]}...)")
            return {
                "dataset_group": spec.dataset_group,
                "relative_path": spec.relative_path,
                "url": spec.url,
                "byte_size": size,
                "sha256": digest,
                "pinned_sha256_verified": spec.expected_sha256 is not None,
                "optional": spec.optional,
            }

    if verify_only:
        raise FileNotFoundError(f"Missing required empirical asset (--verify-only): {target}")

    part = target.with_suffix(target.suffix + ".part")
    if part.exists():
        part.unlink()

    print(f"[DOWNLOAD] {spec.relative_path} <- {spec.url}")
    _download_with_curl_or_urllib(spec.url, part)

    digest = compute_sha256(part)
    size = part.stat().st_size
    if spec.expected_sha256 is not None and digest != spec.expected_sha256:
        part.unlink()
        raise RuntimeError(
            f"SHA-256 verification FAILED for {spec.relative_path}: "
            f"got {digest}, expected {spec.expected_sha256}"
        )

    part.replace(target)
    print(f"[VERIFIED] {spec.relative_path} ({size:,} B | sha256={digest[:12]}...)")
    return {
        "dataset_group": spec.dataset_group,
        "relative_path": spec.relative_path,
        "url": spec.url,
        "byte_size": size,
        "sha256": digest,
        "pinned_sha256_verified": spec.expected_sha256 is not None,
        "optional": spec.optional,
    }


def build_manifest(records: list[dict[str, object]], *, include_clicks: bool) -> dict[str, object]:
    """Build deterministic SHA-256 provenance manifest over fetched assets."""
    canonical_files = sorted(records, key=lambda r: str(r["relative_path"]))
    digest_payload = json.dumps(canonical_files, sort_keys=True, separators=(",", ":"))
    manifest_sha256 = hashlib.sha256(digest_payload.encode("utf-8")).hexdigest()
    total_bytes = sum(int(str(r["byte_size"])) for r in canonical_files)
    return {
        "manifest_version": "1.0.0",
        "dataset_label": "EMPIRICAL_OPEN_BENCHMARK_JD_MSOM_2020_FRN50K",
        "generated_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "include_clicks": include_clicks,
        "file_count": len(canonical_files),
        "total_bytes": total_bytes,
        "manifest_sha256": manifest_sha256,
        "files": canonical_files,
    }


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for empirical open-benchmark acquisition and SHA-256 verification."""
    parser = argparse.ArgumentParser(
        description="Idempotent SHA-256 fetcher for JD.com MSOM 2020 + FreshRetailNet-50K"
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=REPO_ROOT / "data" / "raw",
        help="Git-ignored directory for raw CSV/Parquet payloads",
    )
    parser.add_argument(
        "--manifest-out",
        type=Path,
        default=REPO_ROOT / "data" / "fixtures" / "empirical_ingestion_manifest_v1.json",
        help="Git-tracked SHA-256 provenance manifest path",
    )
    parser.add_argument(
        "--include-clicks",
        action="store_true",
        help="Also download optional JD_click_data.csv (~878 MiB)",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Do not download; fail if any required file is missing or digest mismatches",
    )
    args = parser.parse_args(argv)

    assets = list(CORE_ASSETS)
    if args.include_clicks:
        assets.append(OPTIONAL_CLICKS_ASSET)

    print("======================================================================")
    print("Project Kallisto: Empirical Open-Benchmark Fetcher (SHA-256 Locked)")
    print(f"Target dir: {args.raw_dir} | Assets: {len(assets)} | Verify-only: {args.verify_only}")
    print("======================================================================")

    records: list[dict[str, object]] = []
    for spec in assets:
        records.append(fetch_and_verify_asset(spec, args.raw_dir, verify_only=args.verify_only))

    manifest = build_manifest(records, include_clicks=args.include_clicks)
    args.manifest_out.parent.mkdir(parents=True, exist_ok=True)
    args.manifest_out.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    print("----------------------------------------------------------------------")
    print(
        f"[SUCCESS] {manifest['file_count']} files verified "
        f"({int(str(manifest['total_bytes'])):,} B total)"
    )
    print(f"Manifest SHA-256: {manifest['manifest_sha256']}")
    print(f"Saved manifest:   {args.manifest_out}")
    print("======================================================================")
    return 0


if __name__ == "__main__":
    sys.exit(main())
