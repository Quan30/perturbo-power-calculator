"""Start page: the three questions the calculator answers, and the two ways in."""
import streamlit as st

from services.navigation import ANALYSES, SETUP_PAGE, SUBTITLES, sidebar

st.set_page_config(page_title="PerTurbo Power Calculator", layout="wide")
sidebar()
st.title("PerTurbo Power Calculator")
st.write("How likely is a CRISPR screen to detect an effect, if the effect is real? Start from a fitted screen, choose a "
         "design (cells per guide and sequencing depth), and see what that design could detect. The same design, assumed "
         "effect and target power carry over between the three applications.")

QUESTIONS = {
    "pages/analysis3_screen_power.py": "At a fixed budget, should I collect more cells or sequence them more deeply? "
                                       "Power and cost of every design, the original screen and the best design you can "
                                       "afford.",
    "pages/analysis1_cis_power.py": "If this enhancer, regulatory element or variant changed a nearby gene, would the design "
                                    "detect it? Power for every gene in a genomic window, next to what the real screen found.",
    "pages/analysis2_target_program.py": "If the genes of a pathway, a regulon or your own list responded, how many could the "
                                         "design detect? Power for each gene, next to what the real screen found.",
}
for column, (path, title, _) in zip(st.columns(3), ANALYSES):
    with column:
        st.subheader(title)
        st.caption(SUBTITLES[path])
        st.write(QUESTIONS[path])
        if st.button("Open", key=f"home_{path}", type="primary", width="stretch"):
            st.switch_page(path)

st.divider()
st.markdown(
    "**Two ways in.** Use a reference fit provided with the calculator (the Gasperini K562 enhancer screen, or the "
    "Replogle K562 genome-wide and essential-gene screens), or bring your own screen: run it through PerTurbo, then "
    "choose **My screen** under *Fitted screen* in the sidebar and give the fitted MuData (`fitted.h5mu`) PerTurbo "
    "wrote. If you only have raw counts (AnnData/MuData), fit them here first:")
if st.button(SETUP_PAGE[1]):
    st.switch_page(SETUP_PAGE[0])
