#!/usr/bin/env bash
set -uo pipefail
cd /teamspace/studios/this_studio/rev_experiments
mkdir -p camelyon16_annotations logs
{
  echo "=== CAMELYON16 S3 annotations full inventory + download $(date -u) ==="
  echo "--- full recursive list annotations/ ---"
  aws s3 ls s3://camelyon-dataset/CAMELYON16/annotations/ --recursive --no-sign-request > /tmp/m5_ann_full.txt 2>&1
  wc -l /tmp/m5_ann_full.txt
  head -10 /tmp/m5_ann_full.txt
  tail -5 /tmp/m5_ann_full.txt
  echo "XML_COUNT=$(grep -c '\.xml$' /tmp/m5_ann_full.txt || true)"
  echo "--- list images/ (first 5 and count) ---"
  aws s3 ls s3://camelyon-dataset/CAMELYON16/images/ --no-sign-request > /tmp/m5_img.txt 2>&1 || true
  wc -l /tmp/m5_img.txt; head -5 /tmp/m5_img.txt
  echo "--- list masks/ (first 5 and count) ---"
  aws s3 ls s3://camelyon-dataset/CAMELYON16/masks/ --no-sign-request > /tmp/m5_masks.txt 2>&1 || true
  wc -l /tmp/m5_masks.txt; head -5 /tmp/m5_masks.txt
  echo "--- list evaluation/ ---"
  aws s3 ls s3://camelyon-dataset/CAMELYON16/evaluation/ --no-sign-request > /tmp/m5_eval.txt 2>&1 || true
  wc -l /tmp/m5_eval.txt; head -10 /tmp/m5_eval.txt
  echo "--- download XML annotations only ---"
  aws s3 sync s3://camelyon-dataset/CAMELYON16/annotations/ camelyon16_annotations/ --no-sign-request --exclude '*' --include '*.xml'
  echo "--- local counts ---"
  find camelyon16_annotations -maxdepth 1 -name '*.xml' | wc -l
  du -sh camelyon16_annotations
  ls camelyon16_annotations | head -10
  echo "--- fetch README/license (small text) ---"
  aws s3 cp s3://camelyon-dataset/CAMELYON16/README.md camelyon16_annotations/README_BUCKET.md --no-sign-request || true
  aws s3 cp s3://camelyon-dataset/CAMELYON16/license.txt camelyon16_annotations/LICENSE_BUCKET.txt --no-sign-request || true
} 2>&1 | tee logs/m5_s3_annotations_download.log
