import streamlit as st
import pandas as pd
import os
from datetime import datetime
import PyPDF2
import docx2txt

# Streamlit page config
st.set_page_config(page_title="AI Resume Screening", layout="wide")

# Create processed data folder if not exists
os.makedirs("data/processed", exist_ok=True)

# --- Text extraction functions ---
def extract_text_from_pdf(file):
    text = ""
    pdf_reader = PyPDF2.PdfReader(file)
    for page in pdf_reader.pages:
        text += page.extract_text() or ""
    return text

def extract_text_from_docx(file):
    return docx2txt.process(file)

def extract_text_from_file(uploaded_file):
    if uploaded_file.name.endswith(".pdf"):
        return extract_text_from_pdf(uploaded_file)
    elif uploaded_file.name.endswith(".docx"):
        return extract_text_from_docx(uploaded_file)
    else:
        return ""

# --- UI ---
st.title("📄 AI Resume Screening")
st.write("Upload a job description and resumes to find the best matches.")

# Upload JD
jd_file = st.file_uploader("Upload Job Description (PDF/DOCX)", type=["pdf", "docx"])

# Upload Resumes
resumes = st.file_uploader("Upload Resumes (PDF/DOCX)", type=["pdf", "docx"], accept_multiple_files=True)

if jd_file and resumes:
    with st.spinner("Processing..."):
        jd_text = extract_text_from_file(jd_file)

        results = []
        for resume in resumes:
            resume_text = extract_text_from_file(resume)
            score = len(set(jd_text.lower().split()) & set(resume_text.lower().split()))  # Simple word match score
            results.append({
                "Resume Name": resume.name,
                "Score": score
            })

        df = pd.DataFrame(results)
        df = df.sort_values(by="Score", ascending=False)  # Highest score first

        st.subheader("Matching Results")
        st.dataframe(df)  # Shows only Resume Name & Score
