#!/usr/bin/env python3
"""Cross-tab paper split vs CAMELYON16 XML annotations and slide sizes."""
import sys, os, glob, re
from collections import Counter, defaultdict
sys.path.insert(0, "/teamspace/studios/this_studio/hecbr_sota_camelyon")
from data.loader import load_slides
from data.splitter import split_slides
from config.seeds import SPLIT_SEED

# Load labels without loading cache? load_slides loads ~10GB; use directories directly instead
root = "/teamspace/studios/this_studio/dsmil-wsi/datasets/Camelyon16"
slide_labels = {}
for d, lab in [("0-normal", 0), ("1-tumor", 1)]:
    for p in sorted(glob.glob(os.path.join(root, d, "*.csv"))):
        sid = os.path.splitext(os.path.basename(p))[0]
        slide_labels[sid] = lab
print("slides:", len(slide_labels), "class counts:", Counter(slide_labels.values()))
print("prefix counts:", Counter(s.split("_")[0] for s in slide_labels))

sids = sorted(slide_labels)
b0, bv, bt = split_slides(sids, slide_labels, seed=SPLIT_SEED)
print("paper split sizes base/val/test:", len(b0), len(bv), len(bt))
ann_dir = "/teamspace/studios/this_studio/rev_experiments/camelyon16_annotations"
xml_ids = {os.path.splitext(os.path.basename(p))[0] for p in glob.glob(os.path.join(ann_dir, "*.xml"))}
print("xml ids:", len(xml_ids), "prefix:", Counter(s.split("_")[0] for s in xml_ids))
for name, group in [("base", b0), ("val", bv), ("test", bt)]:
    lab = Counter(slide_labels[s] for s in group)
    pre = Counter(s.split("_")[0] for s in group)
    withxml = [s for s in group if s in xml_ids]
    print(f"{name}: n={len(group)} labels={dict(lab)} prefixes={dict(pre)} with_xml={len(withxml)} xml_prefix={dict(Counter(s.split('_')[0] for s in withxml))}")
    print(f"  xml ids sample: {sorted(withxml)[:20]}")

# XML inside / outside slide ids
print("xml not in slides:", sorted(xml_ids - set(sids))[:10], len(xml_ids - set(sids)))

# Parse PartOfGroup counts
import xml.etree.ElementTree as ET
grp_ann = Counter(); grp_slides = defaultdict(set); per_slide_groups = {}
for p in sorted(glob.glob(os.path.join(ann_dir, "*.xml"))):
    sid = os.path.splitext(os.path.basename(p))[0]
    gs = Counter()
    rootel = ET.parse(p).getroot()
    for a in rootel.findall(".//Annotation"):
        g = a.attrib.get("PartOfGroup", "")
        grp_ann[g] += 1
        gs[g] += 1
        grp_slides[g].add(sid)
    per_slide_groups[sid] = dict(gs)
print("annotation groups overall:", dict(grp_ann))
print("slides by group:", {k: len(v) for k, v in grp_slides.items()})
print("sample per-slide groups:", list(per_slide_groups.items())[:8])
print("exclusion-only slides:", len([s for s,g in per_slide_groups.items() if set(g)=={'Exclusion'}]))

# slide image sizes from /tmp/m5_img.txt
sizes = {}
for line in open("/tmp/m5_img.txt"):
    parts = line.split()
    if len(parts) >= 4 and parts[3].endswith(".tif"):
        sid = parts[3].rsplit(".", 1)[0]
        sizes[sid] = int(parts[2])
print("image sizes parsed:", len(sizes), "total GiB:", sum(sizes.values())/1024**3)
for name, group in [("base", b0), ("val", bv), ("test", bt)]:
    xmlg = [s for s in group if s in xml_ids and s in sizes]
    print(f"{name} xml slides sizes: n={len(xmlg)} total_GiB={sum(sizes[s] for s in xmlg)/1024**3:.2f} min_MiB={min((sizes[s] for s in xmlg), default=0)/1024**2:.0f} max_MiB={max((sizes[s] for s in xmlg), default=0)/1024**2:.0f}")
    print("  sizes MiB:", sorted((round(sizes[s]/1024**2,1), s) for s in xmlg)[:15])
