#!/usr/bin/env bash
set -uo pipefail
cd /teamspace/studios/this_studio/rev_experiments
mkdir -p camelyon16_annotations logs
{
  echo "=== CAMELYON16 S3 inventory $(date -u) ==="
  echo "which aws: $(command -v aws || true)"
  aws --version 2>&1 || true
  echo "--- S3 list annotations/ ---"
  aws s3 ls s3://camelyon-dataset/CAMELYON16/annotations/ --no-sign-request 2>&1 | tee /tmp/m5_ann_ls.txt | head -30
  echo "TOTAL_LINES=$(wc -l < /tmp/m5_ann_ls.txt)"
  echo "XML_COUNT=$(grep -c '\.xml$' /tmp/m5_ann_ls.txt || true)"
  echo "--- S3 top-level ---"
  aws s3 ls s3://camelyon-dataset/CAMELYON16/ --no-sign-request 2>&1 | head -30
} 2>&1 | tee logs/m5_s3_inventory.log
