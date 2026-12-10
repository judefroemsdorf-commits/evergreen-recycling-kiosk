from __future__ import annotations
import importlib
import streamlit as st

st.set_page_config(page_title="EverGreen Training Factory", page_icon="♻️", layout="wide", initial_sidebar_state="expanded")

from evergreen.constants import ensure_dirs
from evergreen.database import init_db

ensure_dirs(); init_db()

PAGES = {
    "♻️ Kid Collection": "evergreen.pages.page_kid_collection",
    "🔬 Admin Review": "evergreen.pages.page_admin_review",
    "✏️ Annotation": "evergreen.pages.page_annotation",
    "🗃️ Dataset Builder": "evergreen.pages.page_dataset_builder",
    "🧪 Training Lab": "evergreen.pages.page_training_lab",
    "🔄 Resume Work": "evergreen.pages.page_resume",
    "📤 Export Package": "evergreen.pages.page_export",
}

st.sidebar.title("♻️ EverGreen")
st.sidebar.caption("YOLO Detection + Pose Training Factory")
st.sidebar.markdown("---")
page = st.sidebar.radio("Navigate", list(PAGES.keys()))
st.sidebar.markdown("---")
st.sidebar.info("Reload-safe: all important actions are saved to SQLite + files immediately.")

module = importlib.import_module(PAGES[page])
module.show()
