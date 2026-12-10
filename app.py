
import streamlit as st
import numpy as np
import pandas as pd
import pickle
import re
import warnings
from bs4 import BeautifulSoup
from fuzzywuzzy import fuzz
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

warnings.filterwarnings("ignore")

# -------------------------------
# PAGE CONFIGURATION
# -------------------------------

st.set_page_config(
    page_title="Duplicate Question Detector",
    page_icon="🔍",
    layout="centered"
)

# -------------------------------
# LOAD MODEL AND VECTORIZER
# -------------------------------

@st.cache_resource
def load_model():

    with open("model.pkl", "rb") as file:
        model = pickle.load(file)

    with open("cv.pkl", "rb") as file:
        cv = pickle.load(file)

    return model, cv


try:
    model, cv = load_model()
except Exception as e:
    st.error(f"Error loading model: {e}")
    st.stop()


# -------------------------------
# STOPWORDS
# -------------------------------

@st.cache_resource
def get_stopwords():

    try:
        return set(stopwords.words("english"))
    except LookupError:
        return set(ENGLISH_STOP_WORDS)


STOP_WORDS = get_stopwords()


# -------------------------------
# TEXT PREPROCESSING
# -------------------------------

def preprocess(q):

    q = str(q).lower().strip()

    q = BeautifulSoup(q, "html.parser").get_text()

    q = q.replace("%", " percent")
    q = q.replace("$", " dollar ")
    q = q.replace("₹", " rupee ")
    q = q.replace("€", " euro ")
    q = q.replace("@", " at ")
    q = q.replace("[math]", "")

    q = q.replace(",000,000,000", "b")
    q = q.replace(",000,000", "m")
    q = q.replace(",000", "k")

    q = re.sub(r"([0-9]+)000000000", r"\1b", q)
    q = re.sub(r"([0-9]+)000000", r"\1m", q)
    q = re.sub(r"([0-9]+)000", r"\1k", q)

    contractions = {
        "ain't": "is not",
        "aren't": "are not",
        "can't": "cannot",
        "could've": "could have",
        "couldn't": "could not",
        "didn't": "did not",
        "doesn't": "does not",
        "don't": "do not",
        "hadn't": "had not",
        "hasn't": "has not",
        "haven't": "have not",
        "he'd": "he would",
        "he'll": "he will",
        "he's": "he is",
        "how's": "how is",
        "i'd": "i would",
        "i'll": "i will",
        "i'm": "i am",
        "i've": "i have",
        "isn't": "is not",
        "it's": "it is",
        "let's": "let us",
        "should've": "should have",
        "shouldn't": "should not",
        "that's": "that is",
        "there's": "there is",
        "they're": "they are",
        "wasn't": "was not",
        "we're": "we are",
        "weren't": "were not",
        "what's": "what is",
        "where's": "where is",
        "who's": "who is",
        "won't": "will not",
        "wouldn't": "would not",
        "you're": "you are"
    }

    q = " ".join(
        contractions.get(word, word)
        for word in q.split()
    )

    q = q.replace("'ve", " have")
    q = q.replace("n't", " not")
    q = q.replace("'re", " are")
    q = q.replace("'d", " would")
    q = q.replace("'ll", " will")
    q = q.replace("'s", " ")

    q = re.sub(r"\W", " ", q)
    q = re.sub(r"\s+", " ", q).strip()

    return q


# -------------------------------
# COMMON WORD FEATURES
# -------------------------------

def common_words(q1, q2):

    w1 = set(q1.split())
    w2 = set(q2.split())

    return len(w1.intersection(w2))


def total_words(q1, q2):

    w1 = set(q1.split())
    w2 = set(q2.split())

    return len(w1) + len(w2)


# -------------------------------
# TOKEN FEATURES
# -------------------------------

def fetch_token_features(q1, q2):

    SAFE_DIV = 0.0001

    token_features = [0.0] * 8

    q1_tokens = q1.split()
    q2_tokens = q2.split()

    if len(q1_tokens) == 0 or len(q2_tokens) == 0:
        return token_features

    q1_non_stop = set(
        word for word in q1_tokens
        if word not in STOP_WORDS
    )

    q2_non_stop = set(
        word for word in q2_tokens
        if word not in STOP_WORDS
    )

    q1_stop = set(
        word for word in q1_tokens
        if word in STOP_WORDS
    )

    q2_stop = set(
        word for word in q2_tokens
        if word in STOP_WORDS
    )

    common_non_stop = len(
        q1_non_stop.intersection(q2_non_stop)
    )

    common_stop = len(
        q1_stop.intersection(q2_stop)
    )

    common_token = len(
        set(q1_tokens).intersection(set(q2_tokens))
    )

    token_features[0] = common_non_stop / (
        min(len(q1_non_stop), len(q2_non_stop)) + SAFE_DIV
    )

    token_features[1] = common_non_stop / (
        max(len(q1_non_stop), len(q2_non_stop)) + SAFE_DIV
    )

    token_features[2] = common_stop / (
        min(len(q1_stop), len(q2_stop)) + SAFE_DIV
    )

    token_features[3] = common_stop / (
        max(len(q1_stop), len(q2_stop)) + SAFE_DIV
    )

    token_features[4] = common_token / (
        min(len(q1_tokens), len(q2_tokens)) + SAFE_DIV
    )

    token_features[5] = common_token / (
        max(len(q1_tokens), len(q2_tokens)) + SAFE_DIV
    )

    token_features[6] = int(
        q1_tokens[-1] == q2_tokens[-1]
    )

    token_features[7] = int(
        q1_tokens[0] == q2_tokens[0]
    )

    return token_features


# -------------------------------
# LENGTH FEATURES
# -------------------------------

def longest_common_substring(q1, q2):

    previous = [0] * (len(q2) + 1)
    longest = 0

    for char1 in q1:

        current = [0] * (len(q2) + 1)

        for j, char2 in enumerate(q2, 1):

            if char1 == char2:
                current[j] = previous[j - 1] + 1
                longest = max(longest, current[j])

        previous = current

    return longest


def fetch_length_features(q1, q2):

    q1_tokens = q1.split()
    q2_tokens = q2.split()

    if not q1_tokens or not q2_tokens:
        return [0.0, 0.0, 0.0]

    abs_len_diff = abs(
        len(q1_tokens) - len(q2_tokens)
    )

    mean_len = (
        len(q1_tokens) + len(q2_tokens)
    ) / 2

    longest_substr_ratio = (
        longest_common_substring(q1, q2)
        / (min(len(q1_tokens), len(q2_tokens)) + 1)
    )

    return [
        abs_len_diff,
        mean_len,
        longest_substr_ratio
    ]


# -------------------------------
# FUZZY FEATURES
# -------------------------------

def fetch_fuzzy_features(q1, q2):

    return [

        fuzz.QRatio(q1, q2),

        fuzz.partial_ratio(q1, q2),

        fuzz.token_sort_ratio(q1, q2),

        fuzz.token_set_ratio(q1, q2)

    ]


# -------------------------------
# QUERY POINT CREATOR
# -------------------------------

def query_point_creator(q1, q2):

    q1 = preprocess(q1)
    q2 = preprocess(q2)

    input_query = []

    # Basic features

    input_query.append(len(q1))
    input_query.append(len(q2))

    input_query.append(len(q1.split()))
    input_query.append(len(q2.split()))

    common = common_words(q1, q2)
    total = total_words(q1, q2)

    input_query.append(common)
    input_query.append(total)

    input_query.append(
        round(common / (total + 0.0001), 2)
    )

    # Token features

    input_query.extend(
        fetch_token_features(q1, q2)
    )

    # Length features

    input_query.extend(
        fetch_length_features(q1, q2)
    )

    # Fuzzy features

    input_query.extend(
        fetch_fuzzy_features(q1, q2)
    )

    # Bag of Words features

    q1_bow = cv.transform([q1]).toarray()
    q2_bow = cv.transform([q2]).toarray()

    return np.hstack((
        np.array(input_query).reshape(1, 22),
        q1_bow,
        q2_bow
    ))


# -------------------------------
# STREAMLIT USER INTERFACE
# -------------------------------

st.title("🔍 Duplicate Question Pair Detection")

st.markdown(
    """
    ### Welcome!

    This application uses Machine Learning to identify
    whether two questions have the same meaning.
    """
)

st.divider()

question1 = st.text_area(
    "Enter First Question",
    placeholder="What is machine learning?"
)

question2 = st.text_area(
    "Enter Second Question",
    placeholder="Explain machine learning."
)

if st.button("Check Duplicate", use_container_width=True):

    if not question1.strip() or not question2.strip():

        st.warning("Please enter both questions.")

    else:

        try:

            input_vector = query_point_creator(
                question1,
                question2
            )

            expected_features = getattr(
                model, "n_features_in_", input_vector.shape[1]
            )

            if input_vector.shape[1] != expected_features:

                st.error(
                    f"Feature mismatch: model expects "
                    f"{expected_features}, but input has "
                    f"{input_vector.shape[1]} features."
                )

            else:

                prediction = model.predict(input_vector)[0]

                st.divider()

                if prediction == 1:

                    st.success(
                        "✅ These questions are DUPLICATE!"
                    )

                else:

                    st.error(
                        "❌ These questions are NOT DUPLICATE."
                    )

                if hasattr(model, "predict_proba"):

                    probability = model.predict_proba(
                        input_vector
                    )[0]

                    st.metric(
                        "Model confidence",
                        f"{max(probability) * 100:.2f}%"
                    )

        except Exception as e:

            st.error(f"Prediction Error: {e}")


st.divider()

st.caption(
    "Developed using Python, Streamlit, NLP and Random Forest."
)
