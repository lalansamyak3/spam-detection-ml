# ============================================================
# SPAM SMS DETECTION - STREAMLIT APPLICATION
# ============================================================

import streamlit as st
import pickle
import re
import string

from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

import nltk

try:
    stop_words = set(stopwords.words("english"))
except:
    nltk.download("stopwords")
    stop_words = set(stopwords.words("english"))


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Spam Detection",
    page_icon="📩",
    layout="centered"
)


# ============================================================
# LOAD MODEL
# ============================================================

with open(
    "model.pkl",
    "rb"
) as model_file:

    model_package = pickle.load(
        model_file
    )


with open(
    "tfidf.pkl",
    "rb"
) as tfidf_file:

    tfidf = pickle.load(
        tfidf_file
    )


model = model_package["model"]

selector = model_package["selector"]

label_encoder = model_package["label_encoder"]


# ============================================================
# TEXT PREPROCESSING
# ============================================================

stemmer = PorterStemmer()


def preprocess_text(text):

    text = text.lower()

    # --------------------------------------------------------
    # FOR LOOP 1 - ALPHANUMERIC CHARACTERS
    # --------------------------------------------------------

    cleaned_text = ""

    for character in text:

        if character.isalnum() or character.isspace():

            cleaned_text += character

        else:

            cleaned_text += " "


    # --------------------------------------------------------
    # FOR LOOP 2 - PUNCTUATION
    # --------------------------------------------------------

    no_punctuation = ""

    for character in cleaned_text:

        if character not in string.punctuation:

            no_punctuation += character

        else:

            no_punctuation += " "


    # --------------------------------------------------------
    # TOKENIZATION
    # --------------------------------------------------------

    words = no_punctuation.split()


    # --------------------------------------------------------
    # FOR LOOP 3 - STOPWORDS + STEMMING
    # --------------------------------------------------------

    processed_words = []

    for word in words:

        if word not in stop_words:

            stemmed_word = stemmer.stem(word)

            processed_words.append(
                stemmed_word
            )


    return " ".join(
        processed_words
    )


# ============================================================
# HEADER
# ============================================================

st.header(
    "📩 SMS Spam Detection"
)

st.write(
    "Enter an SMS message below to determine "
    "whether it is Spam or Ham."
)


# ============================================================
# USER INPUT
# ============================================================

message = st.text_area(
    "Enter your SMS message:",
    height=150,
    placeholder="Example: Congratulations! You have won a free prize..."
)


# ============================================================
# PREDICTION BUTTON
# ============================================================

if st.button(
    "Predict",
    type="primary"
):

    if message.strip() == "":

        st.warning(
            "Please enter a message."
        )

    else:

        # Preprocess input

        cleaned_message = preprocess_text(
            message
        )

        # TF-IDF transformation

        tfidf_features = tfidf.transform(
            [cleaned_message]
        )

        # Feature selection

        selected_features = selector.transform(
            tfidf_features
        )

        # Prediction

        prediction = model.predict(
            selected_features
        )[0]

        # Decode label

        predicted_label = label_encoder.inverse_transform(
            [prediction]
        )[0]


        # ----------------------------------------------------
        # DISPLAY ONLY RESULT
        # ----------------------------------------------------

        if predicted_label == "spam":

            st.error(
                "🚨 SPAM MESSAGE"
            )

        else:

            st.success(
                "✅ HAM / NORMAL MESSAGE"
            )