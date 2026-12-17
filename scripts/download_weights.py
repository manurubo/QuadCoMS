#!/usr/bin/env python3
"""Download the pretrained QuadCoMS epoch-150 checkpoint from Zenodo and verify its SHA-256.

Example:
  python scripts/download_weights.py
"""

import argparse
import hashlib
import os
import sys
import urllib.request

ZENODO_RECORD_ID = "25324511"
DEFAULT_URL = f"https://zenodo.org/records/{ZENODO_RECORD_ID}/files/quadcoms_epoch150.pt?download=1"
EXPECTED_SHA256 = "1a4529250fb7c3f0c52a0bda9a5521ae3b2c72f71c0827feef1fa6d2268e1027"
DEFAULT_OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "model", "quadcoms_epoch150.pt")


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--url", default=DEFAULT_URL, help="Download URL for quadcoms_epoch150.pt.")
    p.add_argument("--out", default=DEFAULT_OUT, help="Destination path (default: model/quadcoms_epoch150.pt).")
    p.add_argument("--force", action="store_true", help="Re-download even if the file already exists.")
    p.add_argument("--skip-checksum", action="store_true", help="Skip SHA-256 verification.")
    args = p.parse_args()

    out_path = os.path.abspath(args.out)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    if os.path.exists(out_path) and not args.force:
        if args.skip_checksum or sha256_file(out_path) == EXPECTED_SHA256:
            print(f"Already present and verified: {out_path}")
            return 0
        print(f"Existing file checksum mismatch; re-downloading: {out_path}")

    tmp_path = out_path + ".part"
    print(f"Downloading {args.url} -> {out_path}")
    try:
        urllib.request.urlretrieve(args.url, tmp_path)
    except Exception as exc:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        print(f"Download failed: {exc}", file=sys.stderr)
        return 1

    if not args.skip_checksum:
        got = sha256_file(tmp_path)
        if got != EXPECTED_SHA256:
            os.remove(tmp_path)
            print(f"SHA-256 mismatch: expected {EXPECTED_SHA256}, got {got}", file=sys.stderr)
            return 1

    os.replace(tmp_path, out_path)
    print(f"Saved and verified: {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
