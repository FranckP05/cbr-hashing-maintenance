#!/usr/bin/env bash
set -uo pipefail
cd /teamspace/studios/this_studio/rev_experiments
mkdir -p camelyon16_wsi_selected logs
SLIDES="test_114 test_073 tumor_058 test_026 tumor_078 test_040 test_016 tumor_031 tumor_064 tumor_011 test_027 test_002 test_108 tumor_102"
{
  echo "=== CAMELYON16 selected WSI download $(date -u) ==="
  echo "slides: $SLIDES"
  for s in $SLIDES; do
    f="camelyon16_wsi_selected/${s}.tif"
    if [ ! -s "$f" ]; then
      t0=$(date +%s)
      aws s3 cp "s3://camelyon-dataset/CAMELYON16/images/${s}.tif" "$f" --no-sign-request --only-show-errors
      rc=$?
      t1=$(date +%s)
      echo "WSI $s rc=$rc download_s=$((t1-t0)) size=$(stat -c%s "$f" 2>/dev/null || echo 0)"
    else
      echo "WSI $s already_exists size=$(stat -c%s "$f")"
    fi
    for kind in mask tissue; do
      localdir="camelyon16_wsi_selected"
      if [ "$kind" = "mask" ]; then
        key="masks/${s}_mask.tif"; out="camelyon16_wsi_selected/${s}_mask.tif"
      else
        key="background_tissue/${s}_tissue.tif"; out="camelyon16_wsi_selected/${s}_tissue.tif"
      fi
      if [ ! -s "$out" ]; then
        aws s3 cp "s3://camelyon-dataset/CAMELYON16/${key}" "$out" --no-sign-request --only-show-errors
        rc=$?
        echo "$kind $s rc=$rc size=$(stat -c%s "$out" 2>/dev/null || echo 0)"
      else
        echo "$kind $s already_exists size=$(stat -c%s "$out")"
      fi
    done
  done
  echo "--- local listing ---"
  ls -lh camelyon16_wsi_selected | tail -45
  du -sh camelyon16_wsi_selected
  df -h /teamspace/studios/this_studio | tail -1
} 2>&1 | tee logs/m5_download_selected.log
