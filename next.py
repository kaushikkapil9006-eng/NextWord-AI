
import streamlit as st
import pickle
import numpy as np
import os

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences


# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="NextWord AI",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==========================================
# 2. FILE PATHS
# ==========================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(BASE_DIR, "lstm_model.h5")
TOKENIZER_PATH = os.path.join(BASE_DIR, "tokenizer.pkl")
MAX_LEN_PATH = os.path.join(BASE_DIR, "max_len.pkl")


# ==========================================
# 3. CUSTOM CSS
# ==========================================

st.markdown("""
<style>

/* Main background */

.stApp {
    background-color: #0B1120;
    color: #F8FAFC;
}

/* Main content */

.block-container {
    max-width: 1150px;
    padding-top: 2rem;
    padding-bottom: 2rem;
}

/* Sidebar */

section[data-testid="stSidebar"] {
    background-color: #111827;
    border-right: 1px solid #293449;
}

/* Main headings */

h1, h2, h3 {
    color: #F8FAFC !important;
}

/* Hero container */

div[data-testid="stVerticalBlockBorderWrapper"] {
    border-radius: 16px;
}

/* Text area */

.stTextArea textarea {
    background-color: #172033 !important;
    color: #FFFFFF !important;
    border: 1px solid #374151 !important;
    border-radius: 12px !important;
    font-size: 16px !important;
}

.stTextArea textarea:focus {
    border: 1px solid #8B5CF6 !important;
}

/* Select box */

.stSelectbox div[data-baseweb="select"] > div {
    background-color: #172033;
    color: white;
    border-radius: 10px;
}

/* Prediction button */

.stFormSubmitButton button {
    width: 100%;
    height: 50px;
    background: linear-gradient(
        90deg,
        #7C3AED,
        #4F46E5
    );
    color: white !important;
    border: none;
    border-radius: 12px;
    font-size: 17px;
    font-weight: 700;
    transition: 0.3s;
}

.stFormSubmitButton button:hover {
    background: linear-gradient(
        90deg,
        #6D28D9,
        #4338CA
    );
    border: none;
}

/* Normal buttons */

.stButton button {
    border-radius: 10px;
}

/* Prediction result */

.result-container {
    background: linear-gradient(
        135deg,
        #1E1B4B,
        #312E81
    );
    border: 1px solid #6366F1;
    border-radius: 18px;
    padding: 30px;
    text-align: center;
}

/* Footer */

footer {
    visibility: hidden;
}

#MainMenu {
    visibility: hidden;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# 4. LOAD MODEL AND RESOURCES
# ==========================================

@st.cache_resource
def load_resources():

    model = load_model(MODEL_PATH)

    with open(TOKENIZER_PATH, "rb") as f:
        tokenizer = pickle.load(f)

    with open(MAX_LEN_PATH, "rb") as f:
        max_len = pickle.load(f)

    return model, tokenizer, max_len


try:

    model, tokenizer, max_len = load_resources()

except Exception as e:

    st.error(f"Error loading model files: {e}")
    st.stop()


# ==========================================
# 5. PREDICTION FUNCTION
# ==========================================

def predict_next_word(text):

    sequence = tokenizer.texts_to_sequences([text])[0]

    if len(sequence) == 0:
        return "Input words not found in vocabulary"

    sequence = pad_sequences(
        [sequence],
        maxlen=max_len - 1,
        padding='pre'
    )

    preds = model.predict(sequence, verbose=0)

    predicted_index = int(np.argmax(preds[0]))

    predicted_word = tokenizer.index_word.get(predicted_index)

    if predicted_word is None:

        return (
            f"No matching word found "
            f"(Index: {predicted_index}, "
            f"Vocabulary size: {len(tokenizer.word_index)})"
        )

    return predicted_word


# ==========================================
# 6. SIDEBAR
# ==========================================

with st.sidebar:

    st.title("🧠 NextWord AI")

    st.caption("INTELLIGENT TEXT PREDICTION")

    st.divider()

    st.subheader("About Project")

    st.write(
        "NextWord AI is a deep learning application "
        "that predicts the next word in a sentence "
        "using a trained LSTM neural network."
    )

    st.divider()

    st.subheader("Technologies")

    st.markdown("""
    - 🐍 Python
    - 🎨 Streamlit
    - 🧠 TensorFlow
    - ⚡ Keras
    - 📊 NumPy
    """)

    st.divider()

    st.subheader("Model Details")

    st.write("Architecture: LSTM")
    st.write("Task: Next Word Prediction")
    st.write("Framework: TensorFlow")

    st.divider()

    st.caption("Built with Python and Deep Learning.")


# ==========================================
# 7. HERO SECTION
# ==========================================

st.title("🧠 NextWord AI")

st.markdown(
    "#### Predict what comes next. Experience intelligent text prediction."
)

st.caption(
    "An LSTM-powered application that predicts the most likely "
    "next word based on your input sentence."
)

st.divider()


# ==========================================
# 8. INPUT SECTION
# ==========================================

st.subheader("✍️ Enter Your Sentence")

st.write(
    "Type a sentence below and let the AI predict your next word."
)

# Example sentences

examples = [
    "Select an example",
    "Artificial intelligence is",
    "I love to learn",
    "The sun is",
    "Machine learning is"
]

selected_example = st.selectbox(
    "Try an example sentence",
    examples
)


# Set default text when an example is selected

if selected_example != "Select an example":

    if st.session_state.get("last_example") != selected_example:

        st.session_state["user_text"] = selected_example
        st.session_state["last_example"] = selected_example


# Input form

with st.form("prediction_form"):

    user_input = st.text_area(
        "Your sentence",
        value=st.session_state.get("user_text", ""),
        placeholder="Example: Artificial intelligence is...",
        height=130
    )

    predict_button = st.form_submit_button(
        "✨ Predict Next Word",
        use_container_width=True
    )


# ==========================================
# 9. PREDICTION RESULT
# ==========================================

if predict_button:

    if user_input.strip() == "":

        st.warning("Please enter a sentence first.")

    else:

        try:

            with st.spinner("🧠 AI is predicting your next word..."):

                next_word = predict_next_word(user_input)

            if next_word.startswith("Input words") or \
               next_word.startswith("No matching"):

                st.warning(next_word)

            else:

                st.divider()

                st.subheader("✨ Prediction Result")

                with st.container(border=True):

                    st.caption("YOUR PREDICTED NEXT WORD")

                    st.title(f"✨ {next_word}")

                    st.success("Prediction generated successfully!")

                    st.caption(
                        "Your LSTM model predicted this word "
                        "based on the input sequence."
                    )

                st.balloons()

        except Exception as e:

            st.error(f"Prediction Error: {e}")


# ==========================================
# 10. HOW IT WORKS
# ==========================================

st.divider()

st.header("🔍 How It Works")

col1, col2, col3 = st.columns(3)

with col1:

    with st.container(border=True):

        st.subheader("📝 Step 01")

        st.write("Enter your sentence into the input field.")


with col2:

    with st.container(border=True):

        st.subheader("🧠 Step 02")

        st.write("The LSTM model processes the input sequence.")


with col3:

    with st.container(border=True):

        st.subheader("✨ Step 03")

        st.write("The model predicts the most likely next word.")


# ==========================================
# 11. FOOTER
# ==========================================

st.divider()

st.caption(
    "🧠 NextWord AI | Built with Python, Streamlit, "
    "TensorFlow and LSTM | © 2026"
)
