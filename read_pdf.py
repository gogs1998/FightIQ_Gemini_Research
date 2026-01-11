import PyPDF2
import sys

def read_pdf(path):
    try:
        reader = PyPDF2.PdfReader(path)
        text = ""
        for page in reader.pages:
            text += page.extract_text() + "\n"
        print(text)
    except Exception as e:
        print(f"Error reading PDF: {e}")

if __name__ == "__main__":
    read_pdf(r'd:/AntiGravity/FightIQ_Gemini_Reseacrch/UFC Prediction Model for Betting.pdf')
