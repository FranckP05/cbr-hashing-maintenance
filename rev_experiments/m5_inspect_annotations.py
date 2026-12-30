#!/usr/bin/env python3
"""Inspect CAMELYON16 XML annotations and local patch assets (M5 inventory)."""
import os, glob, json, xml.etree.ElementTree as ET
from collections import Counter, defaultdict

ANN_DIR = "/teamspace/studios/this_studio/rev_experiments/camelyon16_annotations"
ROOT = "/teamspace/studios/this_studio"

files = sorted(glob.glob(os.path.join(ANN_DIR, "*.xml")))
print(f"XML files: {len(files)}")

prefix = Counter()
per_file = []
total_ann = 0
types = Counter()
names = Counter()
coord_counts = []
empty_files = []

for path in files:
    base = os.path.basename(path)
    pref = base.split("_")[0]
    prefix[pref] += 1
    try:
        tree = ET.parse(path)
        root = tree.getroot()
    except Exception as e:
        print(f"PARSE_ERROR {base}: {e}")
        continue
    anns = root.findall(".//Annotation")
    n = 0
    for a in anns:
        t = a.attrib.get("Type", "")
        nm = a.attrib.get("Name", "")
        types[t] += 1
        names[nm] += 1
        coords = a.findall(".//Coordinate")
        coord_counts.append(len(coords))
        n += 1
    total_ann += n
    per_file.append((base, len(anns), len(root.findall(".//AnnotationGroup"))))
    if n == 0:
        empty_files.append(base)

print(f"prefixes: {dict(prefix)}")
print(f"total <Annotation>: {total_ann}")
print(f"types: {dict(types)}")
print(f"names: {dict(names)}")
print(f"per-file annotation counts: min={min(x[1] for x in per_file)} max={max(x[1] for x in per_file)} mean={sum(x[1] for x in per_file)/len(per_file):.2f}")
print(f"files with 0 annotations: {len(empty_files)} -> {empty_files[:10]}")
if coord_counts:
    print(f"coords per annotation: min={min(coord_counts)} median={sorted(coord_counts)[len(coord_counts)//2]} max={max(coord_counts)}")
print("first 5 files:", per_file[:5])
print("test files count:", prefix.get("test", 0), "tumor files count:", prefix.get("tumor", 0))

# sample raw XML head
if files:
    with open(files[0], "r", errors="replace") as fh:
        sample = fh.read(1200)
    print("--- sample XML head", os.path.basename(files[0]), "---")
    print(sample)

# Local patch/WSI asset search summary (bounded)
print("--- local asset search ---")
for d in ["dsmil-wsi", "hecbr_sota_camelyon", "lsh_camelyon"]:
    p = os.path.join(ROOT, d)
    if not os.path.exists(p):
        print(d, "MISSING")
        continue
    ext = Counter()
    n = 0
    for dirpath, dirnames, filenames in os.walk(p):
        # skip large .git / venv / caches but report names
        for f in filenames:
            n += 1
            e = os.path.splitext(f)[1].lower()
            ext[e] += 1
    print(f"{d}: files={n} top_ext={ext.most_common(12)}")

# list candidate patch/tile/wsi directories or files up to depth 4
print("--- candidate dirs (patch/tile/wsi/slide) ---")
found = []
for dirpath, dirnames, filenames in os.walk(ROOT):
    depth = dirpath[len(ROOT):].count(os.sep)
    if depth > 4:
        dirnames[:] = []
        continue
    low = os.path.basename(dirpath).lower()
    if any(k in low for k in ["patch", "tile", "wsi", "slide", "camelyon"]):
        found.append((dirpath, len(filenames)))
for x in found[:80]:
    print(x)

# README preview
readme = os.path.join(ANN_DIR, "README_BUCKET.md")
if os.path.exists(readme):
    print("--- README_BUCKET.md ---")
    print(open(readme, errors="replace").read()[:4000])
