# Duplicate Question Pair Detection

An NLP and Machine Learning project that identifies whether two given questions have the same meaning.

## 🚀 Live Demo

[**Click Here to Try the Live Application**](https://duplicate-question-detection-pair.streamlit.app/)

## 📌 Project Overview

Duplicate Question Pair Detection is a machine learning application that checks whether two questions are semantically similar or duplicates.

It takes two questions as input and predicts whether they are duplicate questions or not.

## ✨ Features

- Enter two questions for comparison.
- Predict whether the questions are duplicates.
- Text preprocessing and feature extraction.
- Machine Learning-based prediction.
- Interactive web interface using Streamlit.

## 🛠️ Technologies Used

- Python
- Machine Learning
- Natural Language Processing (NLP)
- Scikit-learn
- Pandas
- NumPy
- Streamlit
- CountVectorizer

## 📂 Project Structure

```text
Duplicate-Question-Detection/
│
├── app.py
├── model.pkl
├── cv.pkl
├── question_pair.ipynb
├── train.csv
├── requirements.txt
└── README.md
```

## ⚙️ Run Locally

**1. Clone the repository**

```bash
git clone https://github.com/annuverma888/Duplicate-Question-Detection.git
```

**2. Open the project folder**

```bash
cd Duplicate-Question-Detection
```

**3. Create and activate a virtual environment (optional)**

```bash
python -m venv venv
```

Windows:

```bash
venv\Scripts\activate
```

**4. Install dependencies**

```bash
pip install -r requirements.txt
```

**5. Run the Streamlit application**

```bash
streamlit run app.py
```

## 🧠 How It Works

1. The user enters two questions.
2. The application preprocesses the text.
3. Text features are extracted using CountVectorizer and additional similarity features.
4. The trained Machine Learning model analyzes the questions.
5. The application displays whether the questions are duplicate or not.

## 🎯 Project Objective

The main objective is to identify duplicate questions and reduce repeated content on question-answering platforms.

## 👩‍💻 Developer

**Annu Verma**

---

## 🌐 Try the Project

[**Open Live Demo**](https://duplicate-question-detection-pair.streamlit.app/)

[GitHub Repository](https://github.com/annuverma888/Duplicate-Question-Detection)
