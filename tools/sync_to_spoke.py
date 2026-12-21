#!/usr/bin/env python3
"""Sync a clean tagged or committed p100-kit into a spoke repository and write P100_KIT_MANIFEST.json."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

KIT_ROOT = Path(__file__).resolve().parents[1]
SRC_HEADERS = KIT_ROOT / "include" / "p100_kit"
VERIFIER_SRC = KIT_ROOT / "tools" / "verify_vendored_kit.py"
MANIFEST_NAME = "P100_KIT_MANIFEST.json"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def git_info(allow_dirty: bool) -> tuple[str, str | None, bool]:
    def run_git(*args: str) -> str:
        res = subprocess.run(["git", "-C", str(KIT_ROOT), *args], capture_output=True, text=True)
        return res.stdout.strip() if res.returncode == 0 else ""

    commit = run_git("rev-parse", "HEAD") or "uncommitted"
    tag = run_git("describe", "--tags", "--exact-match") or None
    dirty = bool(run_git("status", "--porcelain"))
    if dirty and not allow_dirty:
        raise SystemExit(
            "ERROR: p100-kit working tree has uncommitted changes. Commit first or pass --allow-dirty."
        )
    return commit, tag, dirty


def read_kit_version() -> str:
    vh = SRC_HEADERS / "version.h"
    m = re.search(r'#define\s+P100_KIT_VERSION_STRING\s+"([^"]+)"', vh.read_text(encoding="utf-8"))
    if not m:
        raise SystemExit(f"ERROR: cannot parse P100_KIT_VERSION_STRING from {vh}")
    return m.group(1)


def sync_one(spoke_root: Path, dest_rel: str, verifier_rel: str | None, allow_dirty: bool, dry_run: bool) -> int:
    commit, tag, dirty = git_info(allow_dirty)
    version = read_kit_version()
    dest = (spoke_root / dest_rel).resolve()

    src_files: list[tuple[Path, str]] = []
    for p in sorted(SRC_HEADERS.rglob("*")):
        if p.is_file() and p.name != ".DS_Store":
            src_files.append((p, p.relative_to(SRC_HEADERS).as_posix()))

    license_src = KIT_ROOT / "LICENSE"
    readme_src = KIT_ROOT / "README.md"
    if license_src.is_file():
        src_files.append((license_src, "LICENSE"))
    if readme_src.is_file():
        src_files.append((readme_src, "README.md"))

    manifest = {
        "schema": 1,
        "upstream_repo": "p100-kit",
        "version": version,
        "tag": tag,
        "commit": commit,
        "dirty": dirty,
        "files": {rel: sha256_file(src) for src, rel in src_files},
    }

    if dry_run:
        print(f"[dry-run] would sync p100-kit v{version} ({commit[:12]}, {len(src_files)} files) -> {dest}")
        if verifier_rel:
            print(f"[dry-run] would copy verifier -> {spoke_root / verifier_rel}")
        return 0

    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True, exist_ok=True)

    for src, rel in src_files:
        out = dest / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, out)

    (dest / MANIFEST_NAME).write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    verifier_dst = None
    if verifier_rel:
        verifier_dst = (spoke_root / verifier_rel).resolve()
        verifier_dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(VERIFIER_SRC, verifier_dst)
        verifier_dst.chmod(0o755)

    vcmd = [sys.executable, str(verifier_dst or VERIFIER_SRC), "--dir", str(dest)]
    res = subprocess.run(vcmd, check=False)
    return res.returncode


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--spoke", type=Path, required=True, help="Path to target spoke repository root")
    ap.add_argument("--dest", required=True, help="Relative destination path inside spoke (e.g. engine/include/p100_kit)")
    ap.add_argument("--verifier", default=None, help="Optional relative path to copy verify_vendored_kit.py into spoke")
    ap.add_argument("--allow-dirty", action="store_true", help="Allow syncing from a dirty p100-kit tree")
    ap.add_argument("--dry-run", action="store_true", help="Preview changes without writing files")
    args = ap.parse_args()
    return sync_one(args.spoke.resolve(), args.dest, args.verifier, args.allow_dirty, args.dry_run)


if __name__ == "__main__":
    raise SystemExit(main())
