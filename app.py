"""Offline Streamlit reader. Only load a locally trained, trusted checkpoint."""
import csv, io, os, re
from pathlib import Path
import numpy as np
import pypdfium2 as pdf
import streamlit as st
import torch
from PIL import Image
from encoder import Manus, VERSION, encode, patches
from decision import scan

st.set_page_config(page_title="Manus | Handwriting study",layout="wide")
st.markdown("""<style>
.block-container{max-width:1150px;padding-top:3rem}
h1,h2,h3{font-family:Georgia,serif!important;letter-spacing:-.025em}
h1{font-size:3.9rem!important}
</style>""",unsafe_allow_html=True)
st.caption("MANUS   /   MANUSCRIPT LABORATORY")
st.title("Whose hand?")
st.write("Locate possible changes in handwriting, then inspect the strokes on either side.")
path = Path(os.getenv("MANUS_MODEL","runs/first/best.pt"))
if not path.is_file():
    st.warning(f"Train a manuscript checkpoint first. Looking for {path}.")
    st.code("python train.py labels.csv")
    st.stop()


@st.cache_resource
def restore(filename,stamp):
    state = torch.load(filename,map_location="cpu",weights_only=True)
    if state["version"]!=VERSION:
        raise ValueError("Preprocessing version mismatch")
    model = Manus()
    model.load_state_dict(state["model"])
    return model.eval(),state["threshold"]


def order(file):
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)",file.name.lower())]


def pages(files):
    for f in sorted(files,key=order):
        f.seek(0)
        if f.name.lower().endswith(".pdf"):
            doc = pdf.PdfDocument(f.getvalue())
            try:
                for i in range(len(doc)):
                    page = doc[i]
                    scale = min(4,2900/max(page.get_size()))
                    bitmap = page.render(scale=scale)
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
    gaps = []
    for t,m in zip(tiles,mask):
        x = cv2.Sobel(t,cv2.CV_32F,1,0)
        y = cv2.Sobel(t,cv2.CV_32F,0,1)
        direction = (np.arctan2(y,x)+np.pi/2)%np.pi
        histogram += np.histogram(direction,12,(0,np.pi),weights=np.hypot(x,y))[0]
        for line in m[::4]:
            ids = np.flatnonzero(line)
            spaces = np.diff(ids)-1
            gaps.extend(spaces[(spaces>=2)&(spaces<40)])
    angle = (histogram.argmax()+.5)*15
    gap = f"{np.median(gaps):.1f} px" if gaps else "unavailable"
    return f"Dominant edge tangent {angle:.1f}° · median horizontal ink gap {gap}"


def strip(tiles):
    # Show six evenly distributed crops in spatial reading order.
    a = tiles[np.linspace(0,len(tiles)-1,6).astype(int)]
    return 255-np.vstack([np.hstack(a[:3]),np.hstack(a[3:])])


def clear():
    st.session_state.pop("study",None)


model,base = restore(str(path),path.stat().st_mtime_ns)
files = st.file_uploader("Choose scans or PDF volumes in natural filename order",
    type=["pdf","png","jpg","jpeg","tif","tiff"],accept_multiple_files=True,on_change=clear)
if files and st.button("Read manuscript",type="primary"):
    clear()
    items = []
    status = st.empty()
    try:
        for name,image in pages(files):
            status.text(f"Reading page {len(items)+1}  |  {name}")
            try:
                tile = patches(image)
            except ValueError as e:
                st.error(f"{name} · {e}. Remove this page or supply a clearer crop.")
                st.stop()
            items.append((name,encode(model,tile),strip(tile),measures(tile)))
    except Exception as e:
        st.error(f"Could not read file. {e}")
        st.stop()
    status.empty()
    if len(items)<2:
        st.info("Add a second page to compare handwriting.")
    else:
        st.session_state.study = items

if "study" not in st.session_state:
    st.stop()
items = st.session_state.study
n = len(items)
z = np.stack([i[1] for i in items])
left,right = st.columns(2)
factor = left.slider("Threshold multiplier",.5,1.5,1.,.05,
    help="Above 1 requires more evidence of change. Only 1 uses the validation threshold.")
minimum = right.slider("Minimum run in pages",1,8,min(2,n//2))
limit = base*factor
labels,signal = scan(z,limit,minimum)
cuts = (np.flatnonzero(np.diff(labels))+1).tolist()
palette = ["#185c59","#a4422c","#574077","#795419","#254b81","#952f59"]
st.subheader("Handwriting timeline")
st.caption(f"{n} pages   /   {len(cuts)} candidate changes   /   "
           f"{len(set(labels))} provisional groups   /   threshold {limit:.3f}")
starts = [0]+cuts
bar = ""
for a,b in zip(starts,cuts+[n]):
    k = int(labels[a])
    bar += (f'<div title="Group {letter(k)}, pages {a+1}–{b}" style="flex:{b-a};'
            f'background:{palette[k%len(palette)]};color:white;overflow:hidden;'
            f'text-align:center;line-height:3rem">{letter(k)}</div>')
st.markdown('<div style="display:flex;gap:2px;border-radius:6px;overflow:hidden">'+bar+'</div>',
            unsafe_allow_html=True)
st.caption("  ·  ".join(f"{letter(int(labels[a]))}   pp. {a+1}–{b}" for a,b in zip(starts,cuts+[n])))
if not cuts:
    st.info("No candidate transition at these settings. Inspect any adjacent pages below.")
options = cuts+[i for i in range(1,n) if i not in cuts]
i = st.selectbox("Compare pages",options,format_func=lambda i:
                 f"{i} → {i+1}"+("   •   possible handover" if i in cuts else ""))
for col,j in zip(st.columns(2),[i-1,i]):
    col.subheader(f"Page {j+1}  ·  {letter(int(labels[j]))}")
    col.image(items[j][2],use_container_width=True)
    col.text(items[j][0])
    col.caption(items[j][3])
st.write(f"Boundary score **{signal[i]:.3f}**   /   direct cosine distance **{1-z[i]@z[i-1]:.3f}**")
st.caption("Higher scores indicate greater differences. The score combines the adjacent distance "
           "and the median across nearby pages. It is not a probability. Crops show normalized "
           "writing. Edge angle and gaps describe the image, including gaps inside letters. They do not explain the network's decision.")
st.warning("Group letters are local hypotheses. Changes in script, ink, image quality or layout "
           "may also produce a boundary. A recurring letter suggests visual similarity only.")
output = io.StringIO()
writer = csv.writer(output)
writer.writerow(["page","group","boundary_score","threshold","candidate","minimum_run"])
for i in range(n):
    writer.writerow([i+1,letter(int(labels[i])),float(signal[i]) if i else "",limit,i in cuts,minimum])
st.download_button("Export timeline",output.getvalue(),"manus.csv","text/csv")
