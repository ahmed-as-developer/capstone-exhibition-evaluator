# 🎓 Capstone Exhibition AI Evaluator

AI-powered evaluation and coaching web app for STEM Capstone teams, built with **Streamlit** and **Google Gemini (`google-genai`)** using the official **Capstone Exhibition Rubric (2024–2025)** in `official_rubric.md`.

## Features
- **3 Evaluation Modes**:
  - **Poster Only** (Criteria 1–9, 90% weight normalized to 100%)
  - **Poster + Video Presentation** (`MP4`, `MOV`, `WEBM`, auto-compressed to 480p if >20 MB)
  - **Poster + Audio-Only Mode** (`MP3`, `WAV`, `M4A` for low bandwidth)
- **Deterministic Rubric Scoring**: Uses `temperature=0.0`, `seed=42`, rubric checklist anchoring, and content-hash caching (`.cache/evaluations/`) so identical posters get consistent scores.
- **Individual Coaching & Anti-Monopoly Check**: Evaluates speaker balance and gives personalized delivery tips.
- **AI Judge Q&A Simulator**: 5 tailored judge questions with typed, microphone (`st.audio_input`), or uploaded audio defense practice.
- **Markdown Export**: Downloadable full evaluation report.

## Run Locally
```powershell
pip install -r requirements.txt
copy .env.example .env
# Add your GEMINI_API_KEY in .env
streamlit run app.py
```

## Deploy to GitHub + Streamlit Community Cloud
1. Create a new repository on [GitHub](https://github.com/new) (e.g. `capstone-exhibition-evaluator`).
2. Push this folder (`.env` is safely excluded by `.gitignore`):
   ```powershell
   git remote add origin https://github.com/<YOUR_USERNAME>/capstone-exhibition-evaluator.git
   git branch -M main
   git push -u origin main
   ```
3. Go to [share.streamlit.io](https://share.streamlit.io/), click **New app**, select your GitHub repo and `app.py`.
4. Open **Advanced settings → Secrets** and add:
   ```toml
   GEMINI_API_KEY = "your_real_gemini_api_key_here"
   GEMINI_MODEL = "gemini-3.5-flash-lite"
   ```
5. Click **Deploy** and share the public URL with your teammates!
