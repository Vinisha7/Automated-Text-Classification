import os
import sys

import streamlit as st

sys.path.append(os.path.abspath("src"))

from prediction.predict import load_model, predict_text


st.set_page_config(
    page_title="Automated Text Classification",
    layout="centered",
)


@st.cache_resource
def get_model():
    return load_model()


with st.spinner("Loading the text classification model..."):
    tokenizer, model, device = get_model()

st.title("Automated Text Classification")
st.write(
    "Enter a news article or research text and the model will classify it "
    "into World, Sports, Business, or Sci/Tech."
)

text = st.text_area(
    "Enter text",
    height=200,
    placeholder="Example: Apple announced a new artificial intelligence processor.",
)

if st.button("Predict Category"):
    if not text.strip():
        st.warning("Please enter some text.")
    else:
        try:
            category, confidence = predict_text(
                text,
                tokenizer,
                model,
                device,
            )

            st.success(f"Predicted Category: {category}")
            st.metric("Confidence", f"{confidence:.2%}")

        except Exception as error:
            st.error(f"Prediction failed: {error}")


st.markdown(
    """
    <div style="
        text-align: center;
        margin-top: 60px;
        padding-top: 20px;
        border-top: 1px solid rgba(255,255,255,0.08);
        color: #888;
        font-size: 14px;
    ">
        Developed by <b>Vinisha</b> 
    </div>
    """,
    unsafe_allow_html=True,
)