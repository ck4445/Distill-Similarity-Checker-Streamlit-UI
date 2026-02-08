from __future__ import annotations

import json
from typing import Dict

import streamlit as st

from distill_similarity_checker_engine import EngineCompareOptions, SimilarityEngine
from preprocess import PreprocessOptions
from scoring import DEFAULT_STYLE_WEIGHTS, LOOSE_STYLE_WEIGHTS, normalize_weights


st.set_page_config(page_title="Writing Style Similarity", page_icon="✍️", layout="wide")


def _build_weights(mode: str, use_custom: bool, sliders: Dict[str, float]) -> Dict[str, float]:
    if use_custom:
        return normalize_weights(sliders)
    if mode == "Loose Style":
        return normalize_weights(LOOSE_STYLE_WEIGHTS)
    return normalize_weights(DEFAULT_STYLE_WEIGHTS)


def _score_text(score_1000: int, percent: float) -> str:
    return f"### Style similarity: **{score_1000} / 1000 ({percent:.2f}%)**"


@st.cache_resource
def _get_engine() -> SimilarityEngine:
    return SimilarityEngine(enable_cache=True, cache_size=128)


def main() -> None:
    st.title("Writing Style Similarity Analyzer")
    st.caption("Topic-independent comparison: writing habits, syntax rhythm, punctuation, and discourse style.")

    with st.sidebar:
        st.subheader("Comparison Settings")
        mode = st.selectbox("Style mode", ["Strict Style", "Loose Style"])
        stability_mode = st.radio(
            "Stability accuracy/speed",
            ["100 = most accurate", "40 = quicker, less accurate"],
            index=0,
        )
        bootstrap_runs = 100 if stability_mode.startswith("100") else 40

        st.markdown("##### Ignore Content")
        ignore_blockquotes = st.checkbox("Ignore quoted blocks", value=False)
        ignore_code_blocks = st.checkbox("Ignore code blocks", value=False)
        ignore_urls = st.checkbox("Ignore URLs", value=True)
        ignore_numbers = st.checkbox("Ignore numbers", value=False)
        strip_headings = st.checkbox("Strip headings", value=False)
        strip_markdown = st.checkbox("Strip markdown syntax", value=False)

        st.markdown("##### Advanced Weights")
        custom = st.checkbox("Use custom weights", value=False)
        w_function = st.slider("Function words", 0.0, 1.0, 0.30, 0.01)
        w_pos = st.slider("POS n-grams", 0.0, 1.0, 0.25, 0.01)
        w_rhythm = st.slider("Rhythm", 0.0, 1.0, 0.15, 0.01)
        w_punct = st.slider("Punctuation/formatting", 0.0, 1.0, 0.15, 0.01)
        w_markers = st.slider("Discourse markers", 0.0, 1.0, 0.10, 0.01)
        w_masked = st.slider("Masked char n-grams", 0.0, 1.0, 0.05, 0.01)
        w_raw = st.slider("Raw char n-grams (Loose only)", 0.0, 1.0, 0.00 if mode == "Strict Style" else 0.05, 0.01)

    col_a, col_b = st.columns(2)
    with col_a:
        text_a = st.text_area("Text A", height=270, placeholder="Paste first writing sample...")
    with col_b:
        text_b = st.text_area("Text B", height=270, placeholder="Paste second writing sample...")

    run = st.button("Compare Style", type="primary", use_container_width=True)
    if not run:
        st.info("Enter both texts and click Compare Style.")
        return
    if not text_a.strip() or not text_b.strip():
        st.error("Both text inputs are required.")
        return

    options = PreprocessOptions(
        ignore_blockquotes=ignore_blockquotes,
        ignore_code_blocks=ignore_code_blocks,
        ignore_urls=ignore_urls,
        ignore_numbers=ignore_numbers,
        strip_headings=strip_headings,
        strip_markdown=strip_markdown,
    )

    weights = _build_weights(
        mode,
        custom,
        {
            "function_words": w_function,
            "pos_ngrams": w_pos,
            "rhythm": w_rhythm,
            "punctuation_formatting": w_punct,
            "markers_stance": w_markers,
            "masked_chargrams": w_masked,
            "raw_chargrams": w_raw,
        },
    )

    progress_label = st.empty()
    progress_bar = st.progress(0)

    def _on_progress(fraction: float, label: str) -> None:
        pct = int(max(0.0, min(1.0, fraction)) * 100)
        progress_label.caption(label)
        progress_bar.progress(pct)

    engine = _get_engine()
    result = engine.compare_texts(
        text_a=text_a,
        text_b=text_b,
        options=EngineCompareOptions(
            mode=mode,
            bootstrap_runs=bootstrap_runs,
            custom_weights=weights if custom else None,
            preprocess=options,
        ),
        progress_callback=_on_progress,
    )
    result["settings"]["stability_mode"] = stability_mode
    progress_label.empty()
    progress_bar.empty()
    final = result["final"]
    sub_scores = result["sub_scores_percent"]
    explain = result["explainability"]
    st.markdown(_score_text(final["score_1_1000"], final["percent"]))

    leakage = final["topic_leakage"]
    risk_color = {"Low": "🟢", "Medium": "🟡", "High": "🔴"}.get(leakage["label"], "🟡")
    st.caption(
        f"{risk_color} Topic leakage risk: **{leakage['label']}** "
        f"(content-word overlap: {leakage['content_overlap_percent']:.2f}%)"
    )
    if leakage["label"] == "High":
        st.warning("High noun/proper-noun overlap detected. Shared topic may still influence some style signals.")
    if explain["short_text_warning"]:
        st.warning("Low stability warning: one sample is under 150 words; rhythm/POS-trigram signals are noisier.")
    if final["stability_band_percent"]:
        st.caption(
            f"Estimated stability band (10th-90th percentile): "
            f"{final['stability_band_percent']['p10']:.2f}% to {final['stability_band_percent']['p90']:.2f}%"
        )

    c1, c2, c3 = st.columns(3)
    c1.metric("Function Words", f"{sub_scores['function_words']:.2f}%")
    c2.metric("POS n-grams", f"{sub_scores['pos_ngrams']:.2f}%")
    c3.metric("Rhythm", f"{sub_scores['rhythm']:.2f}%")
    c4, c5, c6 = st.columns(3)
    c4.metric("Punctuation/Formatting", f"{sub_scores['punctuation_formatting']:.2f}%")
    c5.metric("Markers/Stance", f"{sub_scores['markers_stance']:.2f}%")
    c6.metric("Masked Char n-grams", f"{sub_scores['masked_chargrams']:.2f}%")
    if mode == "Loose Style":
        st.metric("Raw Char n-grams", f"{sub_scores['raw_chargrams']:.2f}%")

    tab1, tab2, tab3, tab4 = st.tabs(
        ["Function Word Deltas", "Rhythm Stats", "Punctuation & Markers", "Masked Preview"]
    )

    with tab1:
        st.dataframe(explain["top_function_word_deltas"], use_container_width=True)
    with tab2:
        st.json(explain["rhythm_stats"], expanded=True)
    with tab3:
        col_p, col_m = st.columns(2)
        with col_p:
            st.write("Punctuation / formatting rates")
            p_rows = [{"feature": k, "text_a": v["a"], "text_b": v["b"]} for k, v in explain["punctuation_rates"].items()]
            st.dataframe(p_rows, use_container_width=True)
        with col_m:
            st.write("Discourse marker rates")
            m_rows = [{"feature": k, "text_a": v["a"], "text_b": v["b"]} for k, v in explain["marker_rates"].items()]
            st.dataframe(m_rows, use_container_width=True)
    with tab4:
        st.write("Content-masked previews (topic-suppressed)")
        st.text_area("Masked A", value=explain["masked_preview"]["a"], height=180, disabled=True)
        st.text_area("Masked B", value=explain["masked_preview"]["b"], height=180, disabled=True)

    st.download_button(
        label="Download Style Report (JSON)",
        data=json.dumps(result, indent=2),
        file_name="style_similarity_report.json",
        mime="application/json",
        use_container_width=True,
    )


if __name__ == "__main__":
    main()
