# small streamlit demo: upload a chest x-ray (or pick one from the test set)
# and it shows normal vs pneumonia + the grad-cam heatmap
#
# run: streamlit run app.py
# NOT a medical tool, just a school/portfolio project

import numpy as np
import streamlit as st
import torch
from PIL import Image
from torchvision import models

from data import CLASSES, XrayDataset, eval_tf
from gradcam import GradCAM, overlay

st.set_page_config(page_title="Chest X-ray Pneumonia Detector", layout="wide")


@st.cache_resource
def load_model():
    m = models.resnet18()
    m.fc = torch.nn.Linear(m.fc.in_features, 2)
    m.load_state_dict(torch.load("models/best.pt", map_location="cpu"))
    m.eval()  # cpu is fine for one image at a time
    return m, GradCAM(m, m.layer4)


@st.cache_resource
def load_test_set():
    return XrayDataset("test", eval_tf)


model, cam = load_model()
test_ds = load_test_set()

st.title("Chest X-ray Pneumonia Detector")
st.caption("ResNet-18 fine-tuned on pediatric chest x-rays + Grad-CAM to show where it looked. "
           "Student project, not for medical use.")

src = st.radio("image", ["pick from test set", "upload my own"], horizontal=True)
img = None
true_label = None
if src == "upload my own":
    f = st.file_uploader("chest x-ray (png/jpg)", type=["png", "jpg", "jpeg"])
    if f:
        img = np.array(Image.open(f).convert("L").resize((224, 224)))
else:
    i = st.slider("test image #", 0, len(test_ds) - 1, 0)
    img = test_ds.images[i]
    true_label = CLASSES[test_ds.labels[i]]

if img is not None:
    x = eval_tf(img).unsqueeze(0)
    heat, probs = cam(x, target_class=1)
    pred = int(probs.argmax())

    c1, c2, c3 = st.columns([1, 1, 1])
    c1.image(img, caption="x-ray", width="stretch")
    # heat * prob: otherwise a normal x-ray still gets a bright map (its just noise scaled up)
    c2.image(overlay(img, heat * probs[1]), caption="grad-cam (red = what pushed it toward pneumonia)",
             width="stretch")
    with c3:
        st.metric("prediction", CLASSES[pred])
        st.write(f"pneumonia probability: **{probs[1]:.1%}**")
        st.progress(float(probs[1]))
        if true_label:
            st.write(f"actual label: **{true_label}**")
        st.caption("if the red area is outside the lungs (like on text or the edge of the image), "
                   "the model is probably using a shortcut, not the actual lung tissue.")
