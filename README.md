# AI-Based Smart Study Planner

## Requirements
- Python 3.11.9
- A Google Gemini API key (optional; required only for AI Assistant)

## Setup (Windows PowerShell)

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Configure Gemini
1. Rename `.env.example` to `.env`.
2. Replace `your_gemini_api_key_here` with your Google Gemini API key.
3. Keep `.env` private; do not upload it to GitHub.

The app also works without a Gemini key; the dashboard, task manager, ML priority prediction,
schedule generator, SQLite storage, and analytics remain available.

## Run

```powershell
streamlit run app.py
```

The SQLite database `study_planner.db` is created automatically in the project folder.

## Notes
- The ML priority classifier is a demonstration model trained on a small illustrative dataset.
  For a production system, train and validate it using a larger, representative dataset.
- The schedule is an estimate and should be adjusted around classes, breaks, and personal commitments.
