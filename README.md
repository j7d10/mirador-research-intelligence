# MIRADOR | Research Intelligence Studio

A portfolio-scale, full-stack demo of survey-quality screening, descriptive analytics, qualitative theme tagging, respondent review, and a dataset-aware research assistant. Core features work without any API key. The optional external LLM synthesis module is deliberately documented last.

> Demo/data note: sample records are synthetic. Risk scores are screening indicators, not fraud probabilities or determinations. Baseline sentiment/theme tagging is keyword-driven. The built-in assistant routes questions to local aggregate calculations and is not autonomous model-driven tool calling.

## Architecture

- **Frontend:** React + Vite, Recharts, Lucide, responsive CSS
- **API:** FastAPI
- **Data/ML:** Pandas, NumPy, Scikit-learn Isolation Forest
- **Data:** demo CSV; uploaded CSV/XLSX stored in API process memory for this demo
- **Core:** no API keys needed
- **Optional:** OpenAI synthesis endpoint (server-side key only)

## Run locally (macOS/Linux)

### 1. Start API
Open Terminal in this repository:

```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m uvicorn app:app --reload --port 8000
```

The API health check is `http://localhost:8000/api/health`; interactive API docs: `http://localhost:8000/docs`.

### 2. Start the React app
Open a **second** terminal at the repository root:

```bash
cd frontend
npm install
npm run dev
```

Open the address Vite prints (normally `http://localhost:5173`). Frontend uses `http://localhost:8000` as the default API. For another API host, create `frontend/.env` with `VITE_API_URL=https://your-api-host` before building.

### 3. Dataset
- Click **Reset demo** to load the included synthetic survey dataset.
- Use **Import dataset** to upload CSV or XLSX.
- CSV/XLSX must contain these columns (column names are case-sensitive): `respondent_id`, `age`, `region`, `brand`, `satisfaction`, `completion_seconds`, `purchase_intent`, `feedback`. `survey_date` is optional.
- Upload is in-memory and replaces the current dataset; restarting the backend restores the sample.

## Modules (API-key-free)

1. Overview: KPI cards, brand satisfaction, baseline sentiment and themes.
2. Quality Audit: search/filter, risk-screening reasons, export records as CSV.
3. Research Insights: theme counts, descriptive observations.
4. Segment Explorer: region and brand comparison.
5. Research Agent: local question routing for risk, brand, theme and region questions.
6. Review Center: review-queue UI with session-only Keep/Exclude choices.

### Screening logic & limitations

- Very short response duration is flagged with a dataset-relative threshold.
- Duplicate text and repetitive response patterns are flagged.
- Isolation Forest (when dataset has enough records) screens unusual combined profiles using duration, rating, age and text length.
- The displayed score combines heuristics and model flags, clipped to 0–100. It is **not calibrated**, and no model performance claim is made.
- Sentiment/theme tags are simple keyword baseline rules.
- The current upload, dataset and review choices are process/session-memory only. This is a demonstration, not production multi-user software.

## Testing / checks

Backend syntax check:

```bash
cd backend
python -m compileall -q app.py generate_data.py
```

Smoke test after running API:

```bash
curl http://localhost:8000/api/health
curl http://localhost:8000/api/overview
curl http://localhost:8000/api/insights
```

Frontend production build:

```bash
cd frontend
npm install
npm run build
```

## Deploy a public demo

This starter is configured for a single Git repository with `frontend/` and `backend/` folders.

### Backend on Render
1. Push this repository to GitHub.
2. Create a Render **Web Service**, select repository.
3. Root directory: `backend`.
4. Build command: `pip install -r requirements.txt`.
5. Start command: `uvicorn app:app --host 0.0.0.0 --port $PORT`.
6. Deploy and copy the service URL (HTTPS).

### Frontend on Vercel
1. Import repository in Vercel.
2. Root directory: `frontend`.
3. Build command: `npm run build`; output directory: `dist`.
4. Add environment variable `VITE_API_URL` with the Render URL, e.g. `https://your-service.onrender.com` (no trailing slash).
5. Deploy.

**Before public use:** restrict CORS to your actual frontend origin (instead of wildcard), add storage/auth/rate limits, handle upload limits and validation, and avoid exposing real participant data. Free-tier service behavior can change.

## Portfolio checklist

- [ ] Capture desktop and mobile screenshots
- [ ] Add short 60–90 sec walkthrough video
- [ ] Explain Isolation Forest and feature signals
- [ ] Add a synthetic labelled evaluation set, precision/recall/F1 and false-positive analysis before making performance claims
- [ ] Add citations/source traceability for generated insights
- [ ] Add persistent review history (database) if time permits

## Optional module — LLM synthesis (configure LAST)

The project core runs without a model key. This optional endpoint synthesizes a user question with selected calculated context. It does not have free-form data access or autonomous tool execution.

1. In the backend environment (never in frontend or GitHub secrets), set `OPENAI_API_KEY`.
2. Optionally set `OPENAI_MODEL` (default `gpt-4o-mini`).
3. Install optional package: `pip install -r requirements-ai.txt`.
4. Restart the API.
5. Send `POST /api/ask_llm` with JSON `{ "question": "..." }`, or test it via `/docs`.

Do not commit a key or put it in a `VITE_` variable. Keep API keys server-side. Optional endpoint is not exposed as a toggle in the frontend in this build; the API route is available for future integration.
