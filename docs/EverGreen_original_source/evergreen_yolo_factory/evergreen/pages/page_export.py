"""Export Package page — download one complete ZIP of the whole project."""
from __future__ import annotations
import streamlit as st
from pathlib import Path

from evergreen.constants import ZIP_PACKAGES_DIR, ensure_dirs
from evergreen.exporter import build_export_zip, get_zip_size_mb


def show():
    st.header("📤 Export Package")
    st.caption("Download a complete ZIP of annotations, datasets, trained weights, and logs — everything needed to continue work on another machine.")

    ensure_dirs()

    include_videos = st.checkbox(
        "Include raw videos",
        value=False,
        help="Raw videos can be large. Uncheck to export only frames, annotations, datasets, and weights.",
    )
    tag = st.text_input("Tag / label for this export", value="complete", placeholder="e.g. pre-amazeum or after-training-v1")

    if st.button("📦 Build export ZIP", type="primary"):
        with st.spinner("Building ZIP…"):
            try:
                out_path = build_export_zip(include_videos=include_videos, tag=tag or "complete")
                size_mb = get_zip_size_mb(out_path)
                st.success(f"✅ ZIP built: `{out_path.name}` ({size_mb:.1f} MB)")

                with open(out_path, "rb") as f:
                    st.download_button(
                        label=f"⬇️ Download {out_path.name}",
                        data=f,
                        file_name=out_path.name,
                        mime="application/zip",
                        use_container_width=True,
                    )
            except Exception as e:
                st.error(f"Export failed: {e}")

    # ── Existing ZIPs ──────────────────────────────────────────────────────────
    st.markdown("---")
    st.subheader("Previously built ZIPs")
    ZIP_PACKAGES_DIR.mkdir(parents=True, exist_ok=True)
    zips = sorted(ZIP_PACKAGES_DIR.glob("*.zip"), reverse=True)
    if not zips:
        st.info("No ZIPs yet.")
    else:
        for z in zips:
            size_mb = get_zip_size_mb(z)
            col1, col2 = st.columns([3, 1])
            col1.markdown(f"`{z.name}` — {size_mb:.1f} MB")
            with open(z, "rb") as f:
                col2.download_button(
                    label="⬇️ Download",
                    data=f,
                    file_name=z.name,
                    mime="application/zip",
                    key=f"dl_{z.name}",
                )
