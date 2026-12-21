"""PerTurbo power calculator: router. Each page draws the shared sidebar (services/navigation.py)."""
import streamlit as st

from services import warmup
from services.navigation import build_navigation

warmup.start()          # load the slow packages, models and data once, in the background

st.set_page_config(page_title="PerTurbo Power Calculator", layout="wide")
build_navigation().run()
