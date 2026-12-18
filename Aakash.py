# GROUP 4: NEWS SUMMARY AND TOPIC TAGS - Streamlit app (for Streamlit Community Cloud or local use)
# Run locally:  streamlit run app.py
# No "!pip" lines and no input() here: a web app cannot use them.

import streamlit as st
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, pipeline

st.set_page_config(page_title="News Summary and Topic Tags", page_icon="📰")

TOPICS = ["Sports", "Cultural", "Academic", "Technical"]
MAX_WORDS = 300

# Fictional example reports (one per topic) so you can demo quickly
SAMPLES = {
    'Inter-department cricket final': 'The inter-department cricket final was held on the main college ground on Saturday morning. The Computer Applications team played against the Commerce team in a twenty over match. Commerce won the toss and chose to bat first. They scored 142 runs for the loss of seven wickets, with their opening batter making 56 runs. In reply, the Computer Applications team lost two early wickets and looked to be in trouble. Their captain, Rohan Verma, then built a partnership of 70 runs with a first year student, Imran Khan. The match went to the last over, when eight runs were needed. Rohan hit a boundary off the fourth ball and the team won by four wickets with one ball to spare. About 300 students watched from the stands. The Principal presented the trophy and named Rohan as player of the match. The sports teacher thanked the volunteers who prepared the pitch and managed the scoreboard. A football tournament is planned for next month.',
    'Freshers welcome evening': 'Senior students hosted a welcome evening for the new batch in the college auditorium on Friday. The programme started with the lighting of a lamp and a short speech by the Principal, who asked the new students to join at least one club. This was followed by three group dances, a skit about the first day at college and a performance by the music band. A talent round invited freshers to sing, recite or act, and nineteen students volunteered. Meera Iyer was chosen as Miss Fresher and Aditya Rao as Mister Fresher after a question round judged by two teachers and one alumna. The auditorium was full, with around 450 people attending, and some students had to stand at the back. The evening ended with snacks and an open dance floor. The student council thanked the decoration team for reusing paper and cloth from earlier events, which kept spending under the planned budget. Photographs will be put up on the notice board next week.',
    'Guest lecture on research methods': 'The economics department invited Professor Kavita Menon to speak on how to begin a small research project. About 120 undergraduate students attended the lecture in seminar hall two. Professor Menon explained how to turn a broad interest into a question that can be answered, and why reading earlier studies saves time. She showed examples of weak and strong survey questions and warned students against asking leading questions. She also spoke about honesty in research, saying that results which do not match expectations should still be reported. During the discussion, students asked how to find reliable sources and how many people a survey should include. The professor advised them to start small and to keep careful notes of every step. The head of the department announced that final year students must submit their research topics by the fifteenth of January. A follow up workshop on writing a reference list will be held in the library after the winter break.',
    'Coding contest': 'The computer science club organised a three hour coding contest in the main computer lab. Sixty four students took part individually and were allowed to use Python, Java or C++. The paper had six problems of increasing difficulty, covering loops, strings, sorting and simple graph questions. An online judge checked each program automatically and showed a live ranking on the projector. Nikhil Gupta solved five problems and finished first, followed by Ananya Das and Harpreet Kaur with four problems each. No participant solved the sixth problem, so a teacher explained its solution after the contest. A short power cut in the second hour paused the event for ten minutes, and the time was added at the end. The club said that many beginners solved at least two problems, which was an encouraging sign. Weekly practice sessions will now run on Tuesdays, where senior members will help new students learn how to test and debug their code.',
}


@st.cache_resource(show_spinner="Loading models (first run takes a few minutes)...")
def load_models():
    # Smaller models are used so the app fits in the limited memory of free hosting
    # Both models ship "safetensors" weights, which the newest torch can load safely.
    # (The old distilbart models only have legacy .bin files and crash with UnpicklingError.)
    name = "google/flan-t5-small"
    tokenizer = AutoTokenizer.from_pretrained(name)
    summ_model = AutoModelForSeq2SeqLM.from_pretrained(name)
    classifier = pipeline("zero-shot-classification",
                          model="typeform/distilbert-base-uncased-mnli")
    return tokenizer, summ_model, classifier


def make_summary(report, tokenizer, summ_model):
    prompt = "Summarize in 2 or 3 sentences: " + report
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
    output = summ_model.generate(**inputs, max_new_tokens=90, min_new_tokens=25, num_beams=4,
                                 no_repeat_ngram_size=3)
    return tokenizer.decode(output[0], skip_special_tokens=True).strip()


def predict_topic(report, classifier):
    result = classifier(report, candidate_labels=TOPICS)
    return result["labels"][0], result["scores"][0]


st.title("📰 News Summary and Topic Tags")
st.caption("Group 4 | NLP and Transformers | Tested only on fictional reports")

tokenizer, summ_model, classifier = load_models()

choice = st.selectbox("Load an example report (optional)", ["(write my own)"] + list(SAMPLES))
default_text = SAMPLES.get(choice, "")
report = st.text_area("Event report", value=default_text, height=250,
                      help=f"Only the first {MAX_WORDS} words are used.")

if st.button("Summarise and tag"):
    words = report.split()
    if len(words) < 40:
        st.warning("Please enter at least 40 words.")
    else:
        if len(words) > MAX_WORDS:
            st.info(f"Report is long: only the first {MAX_WORDS} words are used.")
        text = " ".join(words[:MAX_WORDS])
        with st.spinner("Working..."):
            summary = make_summary(text, tokenizer, summ_model)
            topic, confidence = predict_topic(text, classifier)
        st.subheader("Summary")
        st.write(summary)
        st.subheader("Topic")
        st.write(f"**{topic}** (confidence {confidence:.0%})")
        st.progress(float(confidence))
        st.warning("Check facts before publishing.")
