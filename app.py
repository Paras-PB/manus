"""Offline Streamlit reader. Only load a locally trained, trusted checkpoint."""
import csv, io, os, re
from pathlib import Path
import numpy as np
import pypdfium2 as pdf
import streamlit as st
from PIL import Image
from fast_contour import LONG_SIDE, fit_known, prepare, signature
from decision import local_scores, scan, sustained

import json
from fingerprint import contour, fit_combined, strongest
from inference import features, load_metric

st.set_page_config(page_title="Manus | Handwriting study",layout="wide")
st.markdown("""<style>
.block-container{max-width:1060px;padding:3.4rem 2rem}
h1,h2,h3{font-family:Georgia,serif!important;font-weight:400!important}
h1{font-size:3.65rem!important;letter-spacing:-.04em;padding:0!important}
.kicker{font-size:.7rem;color:#8d4529;letter-spacing:.16em;font-weight:700}
.band{display:flex;gap:3px;overflow:hidden;border-radius:5px;margin:.45rem 0}
.band span{line-height:2.7rem;color:white;text-align:center;overflow:hidden;white-space:nowrap}
@media(max-width:580px){.block-container{padding:3.4rem 1rem}h1{font-size:3rem!important}}
</style>""",unsafe_allow_html=True)
st.markdown('<div class="kicker">DIGITAL PALAEOGRAPHY &nbsp; / &nbsp; HANDWRITING STUDY</div>',unsafe_allow_html=True)
st.title("Manus")
mode = st.radio("Study",["Sample pages","Your scans","Beowulf study"],horizontal=True,
                label_visibility="collapsed")
palette = ["#185c59","#a4422c","#574077","#795419","#254b81","#952f59"]


@st.cache_resource
def restore(filename,stamp):
    import torch
    from encoder import Manus, VERSION
    state = torch.load(filename,map_location="cpu",weights_only=True)
    if state["version"]!=VERSION:
        raise ValueError("Preprocessing version mismatch")
    model = Manus()
    model.load_state_dict(state["model"])
    return model.eval().to(memory_format=torch.channels_last),state["threshold"],state.get("target","writer")


def order(file):
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)",file.name.lower())]


def pages(files,fast=False):
    for f in sorted(files,key=order):
        f.seek(0)
        if f.name.lower().endswith(".pdf"):
            doc = pdf.PdfDocument(f.getvalue())
            try:
                for i in range(len(doc)):
                    page = doc[i]
                    scale = min(4,(LONG_SIDE if fast else 2900)/max(page.get_size()))
                    bitmap = page.render(scale=scale,grayscale=fast)
                    try:
                        yield f"{f.name} / {i+1}",bitmap.to_pil()
                    finally:
                        bitmap.close()
                        page.close()
            finally:
                doc.close()
        else:
            with Image.open(io.BytesIO(f.getvalue())) as im:
                for i in range(getattr(im,"n_frames",1)):
                    im.seek(i)
                    yield f"{f.name} / {i+1}",im


def letter(i):
    return (letter(i//26-1) if i>=26 else "")+chr(65+i%26)


def measures(tiles):
    # Descriptive statistics only. These are independent of the learned encoder.
    import cv2
    mask = tiles>110
    histogram = np.zeros(12)
    # Differences of consecutive ink positions within each row give horizontal gaps.
    rows,cols = np.nonzero(mask[:,::4,:].reshape(-1,tiles.shape[2]))
    gaps = np.diff(cols)-1
    gaps = gaps[(np.diff(rows)==0)&(gaps>=2)&(gaps<40)]
    for t in tiles:
        x = cv2.Sobel(t,cv2.CV_32F,1,0)
        y = cv2.Sobel(t,cv2.CV_32F,0,1)
        direction = (np.arctan2(y,x)+np.pi/2)%np.pi
        histogram += np.histogram(direction,12,(0,np.pi),weights=np.hypot(x,y))[0]
    angle = (histogram.argmax()+.5)*15
    gap = f"{np.median(gaps):.1f} px" if len(gaps) else "unavailable"
    return f"Dominant edge tangent {angle:.1f}° · median horizontal ink gap {gap}"


def samples(tiles):
    # Show six evenly distributed crops in spatial reading order.
    return tiles[np.linspace(0,len(tiles)-1,6).astype(int)]


def strip(a):
    return 255-np.vstack([np.hstack(a[:3]),np.hstack(a[3:])])


def band(labels):
    cuts = (np.flatnonzero(np.diff(labels))+1).tolist()
    starts,ends = [0]+cuts,cuts+[len(labels)]
    bar = ""
    for a,b in zip(starts,ends):
        k = int(labels[a])
        bar += (f'<span title="Group {letter(k)}, pages {a+1}–{b}" '
                f'style="flex:{b-a};background:{palette[k%len(palette)]}">{letter(k)}</span>')
    st.markdown('<div class="band">'+bar+'</div>',unsafe_allow_html=True)
    return cuts


def case_study():
    data = json.loads(Path("results/robustness.json").read_text())
    trace = data["trace"]
    st.subheader("Two hands in Beowulf")
    st.write("The edition places the change on line 3 of **172v** (British Library 175v). "
             "The frozen CNN flagged this page once in a sequence of 26 sides. "
             "It had never trained on this book.")
    band(np.array([r["group"] for r in trace]))
    st.caption("166r – 172r   ·   Group A　 /　 172v – 178v   ·   Group B")
    idx = st.select_slider("Inspect a folio",range(len(trace)),value=13,
                           format_func=lambda i:trace[i]["folio"])
    r = trace[idx]
    for col,label,value in zip(st.columns(3),["Folio","Boundary score","Reference match"],
         [r["folio"],f'{r["signal"]:.3f}' if idx else "—","A" if r["margin"]<0 else "B"]):
        col.metric(label,value)
    st.caption(f'Pair threshold {data["threshold"]:.3f}. The grouping step can merge a jump back '
               'into the preceding group. The reference match uses a separate classifier fitted '
               'to 12 other pages per hand.')
    st.subheader("Where the model struggled")
    st.write("On 56 sides the strongest split still fell at 172v. The timeline also suggested "
             "six changes inside single-hand sections. The two-hand classifier matched 54 of "
             "54 single-hand test pages using labelled references. This one volume cannot "
             "establish accuracy on other books.")
    st.caption("An experimental sustained-change detector added after reviewing this case "
               "flagged 163v and 172v in the longer sequence. This comparison is exploratory.")
    st.table([{"Range":name,"Sides":data[k]["pages"],"Flagged incoming folios":
               ", ".join(data[k]["default_flags"]) or "None"} for k,name in
              [("original","Original"),("extended","Extended"),
               ("first_only","First hand"),("second_only","Second hand")]])
    st.subheader("The complete Beowulf sequence")
    full = json.loads(Path("results/complete.json").read_text())
    st.write(f"These {full['pages']} sides run from 129r through 198v in edition order. "
             "The timeline includes the mixed page 172v. Pair comparisons exclude it.")
    rows = []
    for key,title in [("cnn","Original CNN"),("joint","Combined"),
                      ("shape","Stroke contours"),("fast","Fast contours")]:
        r = full[key]
        rows.append({"Method":title,
                     "Balanced pair accuracy":f'{r["pairs"]["balanced_accuracy"]:.1%}',
                     "Flagged 172v":"Yes" if full["documented"] in r["local"] else "No",
                     "Extra flags":r["extra"],"Median ms/page":r["median_ms"]})
    st.table(rows)
    st.caption("All four use the local detector without reference pages. Timings include JPEG "
               "decoding and feature extraction on a Linux server CPU. The first 98 sides informed "
               "the choice of fast image size, so this is a development comparison.")
    st.caption("Saved measurements from Electronic Beowulf, fifth edition, Kevin Kiernan and "
               "Ionut Emil Iacob. The British Library Board holds the daylight image rights.")
    st.link_button("Open Electronic Beowulf ↗","https://ebeowulf.uky.edu/eBeowulf/CD/main.html")


def describe_page(name,tile,model,reference,method,metric):
    code,descriptor = features(tile,model,method,metric,reference is not None)
    match = None
    if reference is not None:
        w,b = reference
        match = float(descriptor@w+b)
    return name,code,samples(tile),match


@st.cache_data
def example(filename,stamp,method):
    net,_,_ = restore(filename,stamp)
    metric = load_metric()
    with np.load("models/example.npz") as data:
        return [describe_page(name,t,net,None,method,metric) for name,t in zip(data["names"],data["tiles"])]


def clear():
    st.session_state.pop("study",None)
    st.session_state.pop("reference_limit",None)
    st.session_state.pop("use_reference_limit",None)


def extract(image,method):
    if method=="fast":
        return prepare(image)
    from encoder import patches
    return patches(image)


def reference_model(groups,model,method):
    examples = []
    for files in groups:
        current = []
        for name,image in pages(files,fast=method=="fast"):
            tile = extract(image,method)
            if method=="fast":
                current.append(signature(tile))
            else:
                from encoder import encode
                current.append(np.r_[encode(model,tile),contour(tile)])
        examples.append(current)
    if len(examples[0])!=len(examples[1]) or len(examples[0])<2:
        raise ValueError("Supply an equal number of pages per hand, two or more each.")
    x = np.vstack(examples)
    y = np.repeat([0,1],len(examples[0]))
    if method=="fast":
        return fit_known(x,y)
    return fit_combined(x[:,:128],x[:,128:],y),None


def upload(model,method,metric):
    exts = ["pdf","png","jpg","jpeg","tif","tiff"]
    files = st.file_uploader("Choose scans or PDFs in natural filename order",
                             type=exts,accept_multiple_files=True,on_change=clear)
    with st.expander("Optional · Compare two known hands"):
        st.write("Add equally sized sets of separate reference pages. Use at least two per hand. "
                 "A classifier assigns each page to one of those two hands, even "
                 "if a third hand is present.")
        if method=="fast":
            st.caption("With four or more pages per hand, you can also try a timeline threshold "
                       "estimated from the references in Detection settings.")
        refs = [col.file_uploader("Hand "+c,type=exts,accept_multiple_files=True,on_change=clear)
                for col,c in zip(st.columns(2),"AB")]
    if files and st.button("Read manuscript",type="primary"):
        clear()
        status = st.empty()
        items = []
        try:
            reference = cutoff = None
            if any(refs):
                status.text("Learning from references…")
                reference,cutoff = reference_model(refs,model,method)
            for name,image in pages(files,fast=method=="fast"):
                status.text(f"Reading page {len(items)+1}  ·  {name}")
                try:
                    tile = extract(image,method)
                except ValueError as e:
                    raise ValueError(f"{name} · {e}. Remove this page or supply a clearer crop.") from e
                items.append(describe_page(name,tile,model,reference,method,metric))
        except Exception as error:
            st.error(f"Could not analyze the scans. {error}")
            st.stop()
        finally:
            status.empty()
        if len(items)<2:
            st.info("Add a second page to compare handwriting.")
        else:
            st.session_state.study = items
            st.session_state.reference_limit = cutoff
    if "study" not in st.session_state:
        st.stop()
    return st.session_state.study


if mode=="Beowulf study":
    case_study()
    st.stop()

default = "runs/first/best.pt" if Path("runs/first/best.pt").is_file() else "models/catmus.pt"
path = Path("models/catmus.pt" if mode=="Sample pages" else os.getenv("MANUS_MODEL",default))
if not path.is_file():
    st.error(f"Could not find {path}. Check MANUS_MODEL.")
    st.stop()
stamp = path.stat().st_mtime_ns

if mode=="Sample pages":
    st.write("Eight pages from two medieval books, arranged to switch at pages 3 and 7. "
             "Compare the normalized writing on either side of each transition.")

else:
    st.write("Use one page per image or PDF page. Processing stays on the machine running Manus.")


methods = {"shape":"Stroke contours"}
if mode=="Your scans":
    methods["fast"] = "Fast contours"
methods.update(joint="Combined",cnn="Original CNN")
metric = {}
if path.resolve()==Path("models/catmus.pt").resolve():
    method = st.radio("Page comparison",list(methods),format_func=methods.get,
                      index=1 if mode=="Sample pages" else 0,horizontal=True,
                      key="method_"+mode,on_change=clear)

    st.caption({
        "shape":"Normalizes writing size before comparing how ink edges turn.",
        "fast":"For full-page scans at a consistent scale. Uses smaller images and skips the CNN. "
               "Switch to Stroke contours for small crops or changes in magnification.",
        "joint":"Combines contours with the CNN. Best on the comparison across 17 additional books.",
        "cnn":"Original model used in the Beowulf study. Trained to compare books."
    }[method])
else:
    method = "cnn"
if method=="fast":
    model,target = None,"book"
    base = json.loads(Path("models/fast.json").read_text())["threshold"]
else:
    model,base,target = restore(str(path),stamp)
    if method!="cnn":
        metric = load_metric()
        base = float(metric[method])
if mode=="Sample pages":
    items = example(str(path),stamp,method)
else:
    identity = (str(path),stamp,method)
    if st.session_state.get("active_model")!=identity:
        clear()
        st.session_state.active_model = identity
    items = upload(model,method,metric)

n = len(items)
z = np.stack([row[1] for row in items])
known = items[0][3] is not None
custom = False
with st.expander("Detection settings"):
    if known and method=="fast":
        cutoff = st.session_state.get("reference_limit")
        if cutoff is None:
            st.caption("A custom threshold needs four or more distinct pages per hand "
                       "with enough separation between hands.")
        else:
            custom = st.checkbox(f"Use reference threshold ({cutoff:.4f})",key="use_reference_limit",
                                 help="Experimental. This can miss changes when the samples differ "
                                      "from the pages under study. Reference matches stay the same.")
            if custom:
                base = cutoff
    smooth = st.checkbox("Prefer sustained changes",help="Experimental. Compare whole runs and penalize extra boundaries. Short changes may be missed.")
    factor = st.slider("Threshold multiplier",.5,1.5,1.,.05,
                       help="Higher values require a larger difference.")
    minimum = st.slider("Minimum run in pages",1,min(n//2,8),2) if n>=4 else 1
limit = base*factor
if smooth:
    signal = local_scores(z)
    labels = sustained(z,limit,minimum)
    st.caption("Sustained mode uses whole segments for grouping. Scores below still describe local differences.")
else:
    labels,signal = scan(z,limit,minimum)
if known:
    source = "fast contours" if method=="fast" else "both CNN and contour features"
    st.caption(f"Reference A and B follow your examples using {source}. Timeline letters are assigned independently.")
cuts = band(labels)
st.caption("  ·  ".join(f"{letter(int(labels[a]))}   pp. {a+1}–{b}"
                        for a,b in zip([0]+cuts,cuts+[n])))
if target=="book":
    origin = "Reference calibration" if custom else "CATMuS calibration"
    st.caption(f"{origin} · a change can reflect ink, layout or "
               "image quality. Group letters are visual hypotheses.")
if not cuts:
    st.info("No transition flagged with these settings. Inspect any adjacent pair below.")
options = cuts+[i for i in range(1,n) if i not in cuts]
i = st.selectbox("Compare adjacent pages",options,format_func=lambda j:
                 f"{j} → {j+1}"+("   ·   flagged" if j in cuts else ""))
for col,j in zip(st.columns(2),[i-1,i]):
    name,_,crops,margin = items[j]
    col.subheader(f"Page {j+1}  ·  {letter(int(labels[j]))}")
    col.image(strip(crops),width="stretch")
    col.caption(measures(crops))
    if known:
        col.write("Reference match **"+("B" if margin>0 else "A")+"**")
    col.text(name.replace("data/train/paris-bnf-","BnF · "))
st.write(f"Boundary score **{signal[i]:.3f}**　 /　 threshold **{limit:.3f}**")
st.caption("The score combines adjacent and neighborhood distances. Compare scores only within one mode. Angle and spacing are "
           "measured on the six displayed crops. Gaps can fall inside letters.")
if n>=8:
    if st.button("Locate the strongest single split"):
        best = strongest(z,permutations=0)
        st.write(f"If there is one change, the strongest split precedes page **{best['index']+1}**. "
                 "Even a single hand can produce a strongest split.")
if known:
    st.subheader("Reference classification")
    band(np.array([int(r[3]>0) for r in items]))
output = io.StringIO()
writer = csv.writer(output)
writer.writerow(["page","group","local_score","threshold","candidate","minimum_run","detector","representation","reference","threshold_source"])
for j in range(n):
    writer.writerow([j+1,letter(int(labels[j])),float(signal[j]) if j else "",limit,j in cuts,minimum,"sustained" if smooth else "local",method,
                     ("B" if items[j][3]>0 else "A") if known else "","references" if custom else "model"])
st.download_button("Export timeline",output.getvalue(),"manus.csv","text/csv")
if mode=="Sample pages":
    st.caption("Normalized excerpts from BnF Espagnol 256 and NAF 6213 via "
               "[CATMuS Medieval Segmentation](https://huggingface.co/datasets/CATMuS/medieval-segmentation), "
               "Clérice et al. (2024) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).")
