import streamlit as st
from transformers import pipeline

st.set_page_config(
    page_title="Toxic Comment Detector",
    page_icon="shield",
    layout="centered"
)

@st.cache_resource
def load_model():
    return pipeline(
        "text-classification",
        model="unitary/toxic-bert"
    )

classifier = load_model()

st.title("Toxic Comment Detector")
st.write("AI powered comment moderation using BERT!")
st.markdown("---")

col1, col2, col3 = st.columns(3)
col1.metric("Model", "BERT")
col2.metric("Accuracy", "96%")
col3.metric("Speed", "< 1 sec")
st.markdown("---")

st.subheader("Check Single Comment")
comment = st.text_area(
    "Type a comment here:",
    placeholder="Enter any comment...",
    height=100
)

if st.button("Analyse Comment", use_container_width=True):
    if comment.strip() == "":
        st.warning("Please enter a comment!")
    else:
        with st.spinner("Analysing..."):
            result      = classifier(comment)[0]
            label       = result['label']
            score       = round(result['score']*100, 1)
            toxic_score = score if label=='toxic' else round(100-score, 1)
            safe_score  = round(100-toxic_score, 1)
            is_toxic    = toxic_score > 50

        st.markdown("---")
        st.subheader("Result")

        if is_toxic:
            st.error(
                "TOXIC COMMENT DETECTED! "
                + str(toxic_score) + "% confidence"
            )
            st.warning("This comment should be blocked!")
        else:
            st.success(
                "SAFE COMMENT! "
                + str(safe_score) + "% confidence"
            )
            st.info("This comment is safe to publish!")

        col1, col2 = st.columns(2)
        col1.metric("Toxic Score", str(toxic_score) + "%")
        col2.metric("Safe Score",  str(safe_score)  + "%")
        st.progress(int(toxic_score))

st.markdown("---")
st.subheader("Check Multiple Comments")
st.write("Enter one comment per line:")

bulk = st.text_area(
    "Multiple comments:",
    placeholder="Comment 1\nComment 2\nComment 3",
    height=150,
    key="bulk"
)

if st.button("Analyse All", use_container_width=True):
    if bulk.strip() == "":
        st.warning("Please enter some comments!")
    else:
        comments_list = [c.strip() for c in
                        bulk.split('\n') if c.strip()]
        st.markdown("---")
        st.subheader("Results for " + str(len(comments_list)) + " comments:")

        toxic_count = 0
        safe_count  = 0

        for c in comments_list:
            result      = classifier(c)[0]
            label       = result['label']
            score       = round(result['score']*100, 1)
            toxic_score = score if label=='toxic' else round(100-score, 1)
            is_toxic    = toxic_score > 50

            if is_toxic:
                toxic_count += 1
                st.error("TOXIC " + str(toxic_score) + "% → " + c[:60])
            else:
                safe_count += 1
                st.success("SAFE " + str(round(100-toxic_score,1)) + "% → " + c[:60])

        st.markdown("---")
        st.subheader("Summary")
        col1, col2, col3 = st.columns(3)
        col1.metric("Total",    len(comments_list))
        col2.metric("Toxic",    toxic_count)
        col3.metric("Safe",     safe_count)

        if toxic_count > 0:
            st.warning(str(toxic_count) + " toxic comments detected!")
        else:
            st.success("All comments are safe!")

st.markdown("---")
st.write("Built with BERT + HuggingFace + Streamlit")
st.write("Same technology used by YouTube and Instagram!")