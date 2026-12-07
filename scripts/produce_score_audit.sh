#!/usr/bin/env bash
# Full pipeline with the official kit: produce -> score on the format check set -> local audit -> archive.
# usage: MINIATURE_KIT=/path/to/miniature_kit bash scripts/produce_score_audit.sh [out_dir]
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
KIT="${MINIATURE_KIT:-$REPO/kit}"
OUT="${1:-$REPO/run/KONGO_main}"
PY="${PYTHON:-python}"
cd "$KIT/code"
"$PY" -m challenge.cli produce --module "$REPO/submission.py" --target ../data/miniature_target.pt \
  --pool ../data/miniature_finetune_set.npz --recipe "$REPO/recipe.json" --team KONGO --out "$OUT" --device cuda
"$PY" -m challenge.cli score --submission "$OUT" --target ../data/miniature_target.pt \
  --evalset ../data/miniature_format_check_set.npz --device cuda --out "$OUT/../score.json"
"$PY" -m challenge.cli audit --submission "$OUT" --target ../data/miniature_target.pt \
  --pool ../data/miniature_finetune_set.npz --audit-seed 1 --config "$REPO/configs/audit_local.json" \
  --device cuda --out "$OUT/../audit.json"
tar czf "$OUT.tar.gz" -C "$(dirname "$OUT")" "$(basename "$OUT")"
sha256sum "$OUT.tar.gz"
