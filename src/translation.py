# src/translation.py
from googletrans import Translator

translator = Translator()

def translate_to_english(text):
    """Detect language and translate to English if needed."""
    if not text.strip():
        return text  # Return empty if no content

    try:
        detected = translator.detect(text)
        if detected.lang != "en":
            translated = translator.translate(text, src=detected.lang, dest="en")
            return translated.text
        return text
    except Exception as e:
        print(f"Translation error: {e}")
        return text
