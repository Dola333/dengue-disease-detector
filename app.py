from collections import Counter

import pandas as pd
import streamlit as st
from PIL import Image
from ultralytics import YOLO

ACTIONS = {
    "tire": "Store under cover, drill drain holes, or dispose of it.",
    "bucket_drum": "Empty and scrub it, then turn it upside down or cover it tightly.",
    "flower_pot_tray": "Empty saucers and trays, and change vase water every week.",
    "discarded_container": "Remove it and dispose of it properly.",
    "water_tank_open": "Cover it tightly with a lid or fine mesh.",
    "standing_water": "Drain or fill the area, and clear blocked drains.",
}

st.set_page_config(page_title="Dengue Breeding Site Detector", layout="centered")
st.title("Dengue Breeding Site Detector")
st.write(
    "Upload a photo of a yard, rooftop or street. The app looks for containers and "
    "places where water can collect, which mosquitoes can use for breeding."
)
st.caption(
    "Learning prototype. It finds possible breeding sites only, it cannot tell whether "
    "larvae are present, and it does not replace guidance from health authorities."
)


@st.cache_resource
def load_model():
    return YOLO("best.pt")


model = load_model()
conf = st.slider("Confidence threshold", 0.1, 0.9, 0.3, 0.05)

files = st.file_uploader(
    "Upload photo(s)", type=["jpg", "jpeg", "png"], accept_multiple_files=True
)

for f in files:
    image = Image.open(f).convert("RGB")
    result = model.predict(image, conf=conf)[0]
    st.image(result.plot()[..., ::-1], caption=f.name, use_container_width=True)

    found = Counter(model.names[int(b.cls)] for b in result.boxes)
    if not found:
        st.success("No possible breeding sites detected. Please still check the area yourself.")
        continue

    rows = [
        {"Item": name, "Count": count, "What to do": ACTIONS.get(name, "Empty, cover or remove it.")}
        for name, count in found.items()
    ]
    df = pd.DataFrame(rows)

    st.warning(f"{int(df['Count'].sum())} possible breeding site(s) found.")
    st.dataframe(df, hide_index=True)
    st.info("Check these places again every week, because water can collect again after rain.")

    st.download_button(
        "Download results (CSV)", df.to_csv(index=False),
        file_name=f"{f.name}_sites.csv", key="csv_" + f.name,
    )