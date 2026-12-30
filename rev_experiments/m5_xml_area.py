import glob, os, sys, xml.etree.ElementTree as ET, json
sys.path.insert(0,"/teamspace/studios/this_studio/hecbr_sota_camelyon")
from data.splitter import split_slides
from config.seeds import SPLIT_SEED
root="/teamspace/studios/this_studio/dsmil-wsi/datasets/Camelyon16"
labels={}
for d,l in [("0-normal",0),("1-tumor",1)]:
    for p in glob.glob(os.path.join(root,d,"*.csv")):
        labels[os.path.splitext(os.path.basename(p))[0]]=l
sids=sorted(labels); b0,bv,bt=split_slides(sids,labels,seed=SPLIT_SEED)
ann="/teamspace/studios/this_studio/rev_experiments/camelyon16_annotations"
def shoelace(pts):
    s=0.0
    for i in range(len(pts)):
        x1,y1=pts[i]; x2,y2=pts[(i+1)%len(pts)]
        s+=x1*y2-x2*y1
    return abs(s)/2
info={}
for p in sorted(glob.glob(ann+"/*.xml")):
    sid=os.path.splitext(os.path.basename(p))[0]
    r=ET.parse(p).getroot(); ta=0; ea=0; nt=0; ne=0
    for a in r.findall(".//Annotation"):
        pts=[(float(c.attrib["X"]),float(c.attrib["Y"])) for c in a.findall(".//Coordinate")]
        if len(pts)<3: continue
        area=shoelace(pts)
        if a.attrib.get("PartOfGroup")=="Tumor": ta+=area; nt+=1
        elif a.attrib.get("PartOfGroup")=="Exclusion": ea+=area; ne+=1
    info[sid]={"tumor_area_mm2":ta*0.226321**2/1e6,"excl_area_mm2":ea*0.226321**2/1e6,"n_tumor":nt,"n_excl":ne}
sizes={}
for line in open("/tmp/m5_img.txt"):
    q=line.split()
    if len(q)>=4 and q[3].endswith(".tif"): sizes[q[3][:-4]]=int(q[2])
nonexh={"tumor_010","tumor_015","tumor_018","tumor_020","tumor_025","tumor_029","tumor_033","tumor_034","tumor_044","tumor_046","tumor_051","tumor_054","tumor_055","tumor_056","tumor_067","tumor_079","tumor_085","tumor_092","tumor_095","tumor_110"}
# patch area at 20x: 224*0.452642 um => 0.10127 mm side => 0.010255 mm2
pa=(224*0.452642**2/1000)**2
for name,grp in [("base",b0),("val",bv),("test",bt)]:
    c=[s for s in grp if s in info and s not in nonexh]
    c.sort(key=lambda s:-(info[s]["tumor_area_mm2"]-info[s]["excl_area_mm2"]))
    print(f"=== {name} top by tumor area ===")
    for s in c[:15]:
        i=info[s]
        print(f"{s:12s} size={sizes[s]/1024**2:7.1f}MiB tumor={i['tumor_area_mm2']:7.2f}mm2 excl={i['excl_area_mm2']:6.2f} equiv_patches~{(i['tumor_area_mm2']-i['excl_area_mm2'])/pa:7.0f} nT={i['n_tumor']} nE={i['n_excl']}")
json.dump(info,open("/tmp/m5_xml_area.json","w"))
