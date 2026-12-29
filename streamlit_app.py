"""Root entrypoint for Streamlit Community Cloud and direct `streamlit run` launches."""

import os
import runpy
import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

# Bridge Streamlit Cloud Secrets into environment variables before Settings() initializes
try:
    import streamlit as st

    for key, val in st.secrets.items():
        if isinstance(val, (str, int, float, bool)):
            os.environ.setdefault(str(key), str(val))
except Exception:
    pass

runpy.run_module("voiceofchurn.ui.app", run_name="__main__")
