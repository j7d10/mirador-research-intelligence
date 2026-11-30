# MIRADOR | Portfolio entry

**AI-powered research quality and intelligence workspace**

MIRADOR is a full-stack research operations prototype designed to help analysts explore survey datasets, screen response-quality signals, discover feedback themes and investigate results using a data-aware assistant.

### Features
- Survey CSV/XLSX ingestion and validation
- Combined screening using duration heuristics, repeated-text detection and Isolation Forest
- Sentiment and theme tagging baseline
- Brand and regional segment analytics
- Dataset-aware question-routing assistant
- Human review workflow and CSV export
- Optional server-side LLM synthesis endpoint

### Stack
React · Vite · FastAPI · Pandas · Scikit-learn · Recharts

### Important limitations
Demo data is synthetic. The quality score is heuristic and not calibrated; it is not a probability of fraud. Keyword sentiment/theme labels are baseline methods. Uploads and review selections are process/session-only. The local question assistant routes queries by intent, not a fully autonomous model tool-calling agent. The optional LLM route is contextual synthesis, not a general-purpose agent. A labelled evaluation dataset and performance metrics should be added before claims about model accuracy.
