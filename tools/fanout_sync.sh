#!/usr/bin/env bash
# fanout_sync.sh - Propagate pinned p100-kit releases across all registered *-p100 spoke repositories.
# Usage:
#   ./tools/fanout_sync.sh [spokes.json] [--dry-run] [--allow-dirty] [--commit]
set -euo pipefail

KIT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REGISTRY="${1:-$KIT_ROOT/spokes.example.json}"
if [ $# -ge 1 ] && [[ "$1" != --* ]]; then
  shift
fi

DRY_RUN=0
ALLOW_DIRTY=0
DO_COMMIT=0
for arg in "$@"; do
  case "$arg" in
    --dry-run) DRY_RUN=1 ;;
    --allow-dirty) ALLOW_DIRTY=1 ;;
    --commit) DO_COMMIT=1 ;;
    *) echo "Unknown flag: $arg" >&2; exit 2 ;;
  esac
done

[ -f "$REGISTRY" ] || { echo "Registry not found: $REGISTRY" >&2; exit 2; }

python3 - "$KIT_ROOT" "$REGISTRY" "$DRY_RUN" "$ALLOW_DIRTY" "$DO_COMMIT" <<'PY'
import json, subprocess, sys
from pathlib import Path

kit_root = Path(sys.argv[1])
reg_path = Path(sys.argv[2])
dry_run = sys.argv[3] == "1"
allow_dirty = sys.argv[4] == "1"
do_commit = sys.argv[5] == "1"

reg = json.loads(reg_path.read_text(encoding="utf-8"))
spokes = reg.get("spokes", [])
if not spokes:
    raise SystemExit("No spokes registered.")

sync_script = kit_root / "tools" / "sync_to_spoke.py"
kit_sha = subprocess.check_output(["git", "-C", str(kit_root), "rev-parse", "--short", "HEAD"], text=True).strip()

for sp in spokes:
    name = sp["name"]
    repo = (reg_path.parent / sp["repo_path"]).resolve()
    dest = sp["dest_rel"]
    verifier = sp.get("verifier_rel")
    if not repo.is_dir():
        print(f"SKIP {name}: repo directory not present ({repo})")
        continue
    print(f"=== Syncing {name} ({repo}) ===")
    cmd = [sys.executable, str(sync_script), "--spoke", str(repo), "--dest", dest]
    if verifier:
        cmd += ["--verifier", verifier]
    if allow_dirty:
        cmd.append("--allow-dirty")
    if dry_run:
        cmd.append("--dry-run")
    rc = subprocess.call(cmd)
    if rc != 0:
        raise SystemExit(f"Sync failed for {name} (exit {rc})")
    if do_commit and not dry_run:
        paths = [dest] + ([verifier] if verifier else [])
        subprocess.check_call(["git", "-C", str(repo), "add", "--", *paths])
        diff = subprocess.run(["git", "-C", str(repo), "diff", "--cached", "--quiet"])
        if diff.returncode != 0:
            subprocess.check_call([
                "git", "-C", str(repo), "commit", "-m",
                f"p100: sync vendored p100-kit ({kit_sha})"
            ])
        else:
            print(f"  {name}: already up to date (no diff)")
PY
