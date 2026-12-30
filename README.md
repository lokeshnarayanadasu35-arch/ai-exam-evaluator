# AI-Based Exam Evaluator — upgraded

## Features
- Question paper extraction from PDF and image files.
- Handwritten answer-sheet reading from PDF and image files.
- Gemini-based answer evaluation with teacher mark overrides.
- Multilingual response instruction.
- Chat history and downloadable JSON.
- Voice input using Streamlit's audio recorder and Gemini audio transcription.
- Voice output using gTTS.
- PDF and CSV evaluation downloads.
- Dark/light appearance selector.

## Setup (Windows PowerShell)
```powershell
cd ai_exam_evaluator
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
copy .env.example .env
```
Open `.env` and replace the placeholder with your Gemini API key. Then run:
```powershell
streamlit run app.py
```
You can also paste the key into the sidebar. Do not upload or commit `.env`.

## Gemini model
The default is `gemini-2.5-flash`. If your Google AI Studio project does not have access to it, choose a currently available model in the sidebar. Model availability depends on the API project and may change.

## Notes
- Internet access is required for Gemini and gTTS.
- Voice recording support depends on browser permissions and Streamlit version.
- This is a prototype. AI scores are provisional and must be reviewed by a teacher.
- Use consent and institutional privacy safeguards before uploading real student records.
