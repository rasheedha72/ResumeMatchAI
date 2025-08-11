import re
import spacy
from nltk.corpus import stopwords
from typing import List
import PyPDF2
import docx2txt
import os

nlp = spacy.load("en_core_web_sm", disable=["parser", "ner"])

STOPWORDS = set(stopwords.words("english"))

def clean_text(text: str) -> str:
    if not text:
        return ""
    # normalize whitespace
    text = text.replace("\r", " ").replace("\n", " ")
    text = re.sub(r"\s+", " ", text).strip()
    # remove unusual characters, keep basic punctuation
    text = re.sub(r"[^0-9A-Za-z@#%&\-\.\,\'\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def preprocess_text(text: str, lemmatize: bool = True, remove_stopwords: bool = True) -> str:
    text = clean_text(text).lower()
    if text == "":
        return ""
    if lemmatize:
        doc = nlp(text)
        tokens = []
        for tok in doc:
            tok_text = tok.lemma_.strip()
            if not tok_text:
                continue
            if remove_stopwords and tok_text in STOPWORDS:
                continue
            # optionally filter short tokens
            if len(tok_text) < 2:
                continue
            tokens.append(tok_text)
        return " ".join(tokens)
    else:
        # simple token filter
        toks = [t for t in text.split() if (not remove_stopwords or t not in STOPWORDS)]
        return " ".join(toks)

def extract_text_from_file(file):
    """
    Extract text from a file path or a Streamlit UploadedFile object.
    Args:
        file: str path or UploadedFile object
    Returns:
        str: extracted text
    """
    import io
    import PyPDF2
    import docx2txt
    
    # Check if it's a file path or UploadedFile object
    if isinstance(file, str):
        # It's a file path on disk
        ext = os.path.splitext(file)[1].lower()
        if ext == ".pdf":
            with open(file, "rb") as f:
                reader = PyPDF2.PdfReader(f)
                text = ""
                for page in reader.pages:
                    text += page.extract_text() or ""
                return text
        elif ext == ".docx":
            return docx2txt.process(file)
        elif ext == ".txt":
            with open(file, "r", encoding="utf-8") as f:
                return f.read()
        else:
            return ""
    else:
        # It's a Streamlit UploadedFile object
        ext = os.path.splitext(file.name)[1].lower()
        if ext == ".pdf":
            reader = PyPDF2.PdfReader(file)
            text = ""
            for page in reader.pages:
                text += page.extract_text() or ""
            return text
        elif ext == ".docx":
            # docx2txt requires a file path, so save temporarily
            import tempfile
            with tempfile.NamedTemporaryFile(delete=True, suffix=".docx") as tmp:
                tmp.write(file.read())
                tmp.flush()
                return docx2txt.process(tmp.name)
        elif ext == ".txt":
            return file.read().decode("utf-8")
        else:
            return ""
