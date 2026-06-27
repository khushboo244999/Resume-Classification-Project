#!/usr/bin/env python
# coding: utf-8

# In[ ]:


import streamlit as st
import pickle
import re
import docx
import PyPDF2
import pandas as pd
import matplotlib.pyplot as plt
from collections import Counter

# ===============================
# LOAD MODEL & VECTORIZER
# ===============================
model = pickle.load(open("svm_model.pkl", "rb"))
vectorizer = pickle.load(open("tfidf_vectorizer.pkl", "rb"))

# ===============================
# TEXT CLEANING
# ===============================
def clean_text(text):
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"[^A-Za-z ]+", " ", text)
    text = text.lower()
    return text

# ===============================
# FILE READERS
# ===============================
def read_pdf(file):
    reader = PyPDF2.PdfReader(file)
    text = ""
    for page in reader.pages:
        if page.extract_text():
            text += page.extract_text()
    return text

def read_docx(file):
    doc = docx.Document(file)
    return " ".join([para.text for para in doc.paragraphs])

# ===============================
# SKILL EXTRACTION
# ===============================
SKILLS = [
    "python", "java", "sql", "machine learning", "deep learning",
    "data analysis", "nlp", "pandas", "numpy", "excel",
    "tableau", "power bi", "html", "css", "javascript", "react"
]

def extract_skills(text):
    return sorted(set(skill for skill in SKILLS if skill in text))

# ===============================
# WORD INSIGHTS
# ===============================
def word_insights(text, top_n=10):
    words = text.split()
    word_count = len(words)
    common_words = Counter(words).most_common(top_n)
    keywords_df = pd.DataFrame(common_words, columns=["Word", "Frequency"])
    return word_count, keywords_df

def resume_length_insight(word_count):
    if word_count < 300:
        return "📄 Resume is too short"
    elif 300 <= word_count <= 900:
        return "✅ Resume length is optimal"
    else:
        return "⚠️ Resume is too long"

# ===============================
# KEYWORD BAR CHART
# ===============================
def plot_keyword_chart(keywords_df):
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.barh(keywords_df["Word"], keywords_df["Frequency"])
    ax.set_xlabel("Frequency")
    ax.set_ylabel("Keywords")
    ax.set_title("Top Resume Keywords")
    ax.invert_yaxis()
    st.pyplot(fig)

# ===============================
# STREAMLIT UI
# ===============================
st.set_page_config(page_title="Resume Classification - SVM", layout="centered")
st.title("📄 Resume Classification System (SVM)")
st.write("Upload a resume or paste resume text to predict category and view insights")

input_option = st.radio(
    "Choose Input Method",
    ["Upload Resume File", "Paste Resume Text"]
)

resume_text = ""

if input_option == "Upload Resume File":
    uploaded_file = st.file_uploader(
        "Upload Resume (PDF / DOCX)",
        type=["pdf", "docx"]
    )
    if uploaded_file:
        if uploaded_file.type == "application/pdf":
            resume_text = read_pdf(uploaded_file)
        else:
            resume_text = read_docx(uploaded_file)

elif input_option == "Paste Resume Text":
    resume_text = st.text_area("Paste Resume Content Here", height=250)

# ===============================
# PREDICTION & INSIGHTS
# ===============================
if resume_text.strip() != "":
    cleaned_text = clean_text(resume_text)
    vectorized_text = vectorizer.transform([cleaned_text])

    if st.button("Predict Resume Category"):
        prediction = model.predict(vectorized_text)[0]

        # Insights
        word_count, keywords_df = word_insights(cleaned_text)
        skills_found = extract_skills(cleaned_text)

        st.success(f"🎯 Predicted Resume Category: **{prediction}**")

        st.subheader("📊 Resume Insights")
        st.write(f"**Total Words:** {word_count}")
        st.write(resume_length_insight(word_count))

        if skills_found:
            st.write("🛠️ **Detected Skills:**")
            st.write(", ".join(skills_found))
        else:
            st.warning("No predefined skills detected")

        st.subheader("🔑 Top Keywords")
        st.dataframe(keywords_df)

        st.subheader("📈 Keyword Frequency Chart")
        plot_keyword_chart(keywords_df)


# In[ ]:




