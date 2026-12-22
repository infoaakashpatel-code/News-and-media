import streamlit as st
from transformers import pipeline, AutoTokenizer, AutoModelForSeq2SeqLM

TOPICS = ["sports", "cultural", "academic", "technical"]

@st.cache_resource  # load models only once
def load_models():
    name = "sshleifer/distilbart-cnn-12-6"
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForSeq2SeqLM.from_pretrained(name)
    classifier = pipeline("zero-shot-classification",
                          model="facebook/bart-large-mnli")
    return tok, model, classifier

st.title("News Summary and Topic Tags")
report = st.text_area("Event report (max 300 words)", height=250)

if st.button("Summarise"):
    words = report.split()
    if not words:
        st.warning("Please paste a report.")
    else:
        text = " ".join(words[:300])
        with st.spinner("Working..."):
            tok, model, classifier = load_models()
            inputs = tok(text, return_tensors="pt",
                         truncation=True, max_length=1024)
            ids = model.generate(**inputs, min_length=30,
                                 max_length=90, num_beams=4)
            summary = tok.decode(ids[0], skip_special_tokens=True)
            result = classifier(text, TOPICS)

        st.subheader("Summary")
        st.write(summary.strip())
        st.subheader("Topic")
        st.write(f"{result['labels'][0]} ({result['scores'][0]:.2f})")
        st.info("Check facts before publishing.")
