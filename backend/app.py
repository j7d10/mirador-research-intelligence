from pathlib import Path
import io, re, os
import pandas as pd
import numpy as np
from fastapi.responses import StreamingResponse
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.metrics.pairwise import cosine_similarity
from collections import Counter

BASE=Path(__file__).parent
DATA=BASE/'data'/'sample_survey.csv'
app=FastAPI(title='MIRADOR Intelligence API',version='1.0.0')
app.add_middleware(CORSMiddleware,allow_origins=['*'],allow_methods=['*'],allow_headers=['*'])
UPLOAD_DATA=BASE/'data'/'current_upload.csv'

current_df=pd.read_csv(DATA) if DATA.exists() else pd.DataFrame()
REQUIRED=['respondent_id','age','region','brand','satisfaction','completion_seconds','purchase_intent','feedback']

def prepare(df):
    df=df.copy()
    for col in ['age','satisfaction','completion_seconds']:
        if col in df: df[col]=pd.to_numeric(df[col],errors='coerce')
    df=df.dropna(subset=['satisfaction']).reset_index(drop=True)
    df['feedback']=df.get('feedback',pd.Series(['']*len(df))).fillna('').astype(str)
    df['risk_score'],df['risk_reasons']=score_rows(df)
    df['sentiment']=df.feedback.map(sentiment)
    df['theme']=df.feedback.map(theme)
    return df

def sentiment(s):
    pos=['great','excellent','reliable','resolved','smooth','recommend','good','easy']
    neg=['poor','drains','difficult','slow','high','issue','bad','quickly']
    t=s.lower(); p=sum(x in t for x in pos); n=sum(x in t for x in neg)
    return 'Positive' if p>n else 'Negative' if n>p else 'Neutral'

def theme(s):
    t=s.lower()
    for name,words in [('Battery',['battery']),('Price',['price','value','cost']),('Support',['support','service']),('Performance',['performance','slow']),('Design',['design']),('Camera',['camera']),('Delivery',['delivery'])]:
        if any(w in t for w in words): return name
    return 'Other'

def score_rows(df):
    n=len(df); scores=np.zeros(n); reasons=[[] for _ in range(n)]
    if n==0:return scores,reasons
    sec=pd.to_numeric(df.get('completion_seconds',pd.Series([0]*n)),errors='coerce').fillna(0)
    q1=sec.quantile(.25); q3=sec.quantile(.75); iqr=max(q3-q1,1)
    fast=sec < max(30, q1-1.5*iqr)
    for i in np.where(fast)[0]: scores[i]+=30; reasons[i].append('Very short completion time')
    text=df.feedback.fillna('').astype(str).str.lower().str.strip()
    dup=text.duplicated(keep=False)&text.ne('')
    for i in np.where(dup)[0]: scores[i]+=25; reasons[i].append('Repeated feedback text')
    repet=text.map(lambda s: bool(re.search(r'\b(\w+)\b(?:\s+\1\b){2,}',s)) or len(set(s.split()))<=2 and len(s.split())>=4)
    for i in np.where(repet)[0]: scores[i]+=25; reasons[i].append('Repetitive response pattern')
    features=pd.DataFrame({'time':sec,'score':pd.to_numeric(df.get('satisfaction',pd.Series([3]*n)),errors='coerce').fillna(3),'age':pd.to_numeric(df.get('age',pd.Series([35]*n)),errors='coerce').fillna(35),'text_length':text.str.len()})
    if n>=20:
        try:
            model=IsolationForest(n_estimators=120,contamination='auto',random_state=42)
            scaled=StandardScaler().fit_transform(features); pred=model.fit_predict(scaled); raw=model.decision_function(scaled)
            flagged=pred==-1
            for i in np.where(flagged)[0]: scores[i]+=20; reasons[i].append('Unusual combined response profile')
        except Exception: pass
    scores=np.clip(scores,0,100)
    return scores,[r if r else ['No screening signals detected'] for r in reasons]

def clean(df):
    missing=[c for c in REQUIRED if c not in df.columns]
    if missing: raise HTTPException(400, f'Missing required columns: {", ".join(missing)}')
    df=df[REQUIRED+([c for c in ['survey_date'] if c in df.columns])]
    return prepare(df)

current_df=prepare(current_df) if not current_df.empty else current_df
@app.get('/api/health')
def health(): return {'status':'ok','rows':len(current_df),'version':'1.0.0'}
@app.get('/api/overview')
def overview():
    if current_df.empty: raise HTTPException(400,'No dataset loaded')
    df=current_df
    return {'total':len(df),'avg_satisfaction':round(float(df.satisfaction.mean()),2),'high_risk':int((df.risk_score>=50).sum()),'risk_pct':round(float((df.risk_score>=50).mean()*100),1),'positive_pct':round(float((df.sentiment=='Positive').mean()*100),1),'sentiment':df.sentiment.value_counts().to_dict(),'brand':df.groupby('brand').agg(count=('respondent_id','count'),satisfaction=('satisfaction','mean'),risk=('risk_score','mean')).round(2).reset_index().to_dict('records'),'theme':df.theme.value_counts().rename_axis('theme').reset_index(name='count').to_dict('records'),'region':df.region.value_counts().to_dict()}
@app.get('/api/responses')
def responses(risk_only:bool=False):
    df=current_df
    if risk_only: df=df[df.risk_score>=35]
    return df.to_dict('records')
@app.get('/api/insights')
def insights():
    df=current_df
    if df.empty: return {'themes':[],'insights':[]}
    themes=df.groupby('theme').agg(count=('respondent_id','count'),avg_satisfaction=('satisfaction','mean'),negative=('sentiment',lambda s:int((s=='Negative').sum()))).reset_index().sort_values('count',ascending=False)
    lowest=df.groupby('brand').satisfaction.mean().sort_values()
    highest_risk=df[df.risk_score>=35]
    return {'themes':themes.round(2).to_dict('records'),'insights':[f'{lowest.index[0]} has the lowest average satisfaction ({lowest.iloc[0]:.2f}/5) among brands in this dataset.',f'{len(highest_risk)} responses meet the review threshold (risk score ≥ 35).',f'{df.theme.value_counts().index[0]} is the most frequently tagged feedback theme.']}
@app.post('/api/upload')
async def upload(file: UploadFile = File(...)):
    global current_df

    if not file.filename.lower().endswith(('.csv', '.xlsx')):
        raise HTTPException(400, 'Upload a CSV or Excel file')

    try:
        data = await file.read()

        df = (
            pd.read_csv(io.BytesIO(data))
            if file.filename.lower().endswith('.csv')
            else pd.read_excel(io.BytesIO(data))
        )

        if df.empty:
            raise HTTPException(400, 'Empty dataset')

        # Normalize columns
        import re
        df.columns = [
            re.sub(r'[^a-z0-9_]', '_', c.strip().lower())
            for c in df.columns
        ]

        required = {'satisfaction', 'feedback'}
        missing = required - set(df.columns)

        if missing:
            raise HTTPException(
                400, f'Missing required columns: {", ".join(missing)}'
            )

        # Validate and clean
        df = df.drop_duplicates()
        df['feedback'] = df['feedback'].fillna('').astype(str).str.strip()
        df['satisfaction'] = pd.to_numeric(
            df['satisfaction'], errors='coerce'
        )
        df = df.dropna(subset=['satisfaction'])
        df = df[df['satisfaction'].between(1, 5)]

        if df.empty:
            raise HTTPException(400, 'No valid survey responses remain')

        current_df = clean(df)
        current_df.to_csv(UPLOAD_DATA, index=False)

        analysis = {
            'total_records': len(current_df),
            'average_satisfaction': round(
                float(current_df.satisfaction.mean()), 2
            ),
            'positive': int((current_df.satisfaction >= 4).sum()),
            'neutral': int((current_df.satisfaction == 3).sum()),
            'negative': int((current_df.satisfaction <= 2).sum()),
            'feedback_records': int(
                (current_df.feedback.astype(str).str.strip() != '').sum()
            ),
        }

        return {
            'loaded': len(current_df),
            'columns': list(current_df.columns),
            'analysis': analysis
        }

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(400, f'Could not process file: {e}')
@app.post('/api/reset')
def reset():
    global current_df
    current_df = prepare(pd.read_csv(DATA))
    if UPLOAD_DATA.exists():
        UPLOAD_DATA.unlink()
    return {'loaded': len(current_df)}
@app.post('/api/ask')
def ask(payload: dict):
    q = str(payload.get('question', '')).lower().strip()
    df = current_df

    if not q:
        raise HTTPException(400, 'Enter a question')
    if df.empty:
        raise HTTPException(400, 'No dataset loaded')

    evidence = []
    total = len(df)

    if any(k in q for k in ['risk', 'fraud', 'suspicious', 'quality', 'flag']):
        subset = df[df.risk_score >= 35].sort_values(
            'risk_score', ascending=False
        )
        answer = (
            f'{len(subset)} of {total} responses meet the review threshold '
            f'(risk score ≥ 35). These are screening signals, not proof of fraud.'
        )
        evidence = subset.head(10)[
            ['respondent_id', 'risk_score', 'risk_reasons', 'feedback']
        ].to_dict('records')

    elif any(k in q for k in ['region', 'segment', 'geographic']):
        agg = df.groupby('region').agg(
            responses=('respondent_id', 'count'),
            satisfaction=('satisfaction', 'mean'),
            risk=('risk_score', 'mean')
        ).round(2).sort_values('satisfaction')

        lowest = agg.index[0]
        highest = agg.index[-1]

        answer = (
            f'{lowest} has the lowest average satisfaction '
            f'({agg.loc[lowest, "satisfaction"]:.2f}/5), while '
            f'{highest} has the highest '
            f'({agg.loc[highest, "satisfaction"]:.2f}/5).'
        )
        evidence = agg.reset_index().to_dict('records')

    elif any(k in q for k in ['brand', 'compare', 'comparison']):
        agg = df.groupby('brand').agg(
            responses=('respondent_id', 'count'),
            satisfaction=('satisfaction', 'mean'),
            risk=('risk_score', 'mean'),
            positive=('sentiment', lambda s: int((s == 'Positive').sum())),
            negative=('sentiment', lambda s: int((s == 'Negative').sum()))
        ).round(2).sort_values('satisfaction')

        lowest = agg.index[0]
        highest = agg.index[-1]

        answer = (
            f'{lowest} has the lowest satisfaction '
            f'({agg.loc[lowest, "satisfaction"]:.2f}/5), while '
            f'{highest} has the highest '
            f'({agg.loc[highest, "satisfaction"]:.2f}/5). '
            f'The table includes satisfaction, response volume, risk and sentiment.'
        )
        evidence = agg.reset_index().to_dict('records')

    elif any(k in q for k in ['theme', 'complaint', 'pain point', 'issue']):
        agg = df.groupby('theme').agg(
            count=('respondent_id', 'count'),
            satisfaction=('satisfaction', 'mean'),
            negative=('sentiment', lambda s: int((s == 'Negative').sum()))
        ).round(2).sort_values('count', ascending=False)

        dominant = agg.index[0]

        answer = (
            f'{dominant} is the most frequent feedback theme, '
            f'with {int(agg.loc[dominant, "count"])} responses. '
            f'Theme breakdown also includes satisfaction and negative response counts.'
        )
        evidence = agg.reset_index().to_dict('records')

    elif any(k in q for k in ['sentiment', 'positive', 'negative', 'neutral']):
        counts = df.sentiment.value_counts()
        negative = df[df.sentiment == 'Negative']
        answer = (
            f'Sentiment distribution: '
            f'{int(counts.get("Positive", 0))} positive, '
            f'{int(counts.get("Neutral", 0))} neutral and '
            f'{int(counts.get("Negative", 0))} negative responses. '
            f'Sentiment labels use baseline keyword classification.'
        )
        evidence = negative.head(10)[
            ['respondent_id', 'sentiment', 'theme', 'feedback']
        ].to_dict('records')

    elif any(k in q for k in ['time', 'speed', 'duration', 'fast']):
        median = df.completion_seconds.median()
        mean = df.completion_seconds.mean()
        short = int((df.completion_seconds < 30).sum())

        answer = (
            f'Median completion time is {median:.1f} seconds, '
            f'mean completion time is {mean:.1f} seconds, '
            f'and {short} responses took less than 30 seconds.'
        )
        evidence = df.sort_values('completion_seconds').head(10)[
            ['respondent_id', 'completion_seconds', 'risk_score']
        ].to_dict('records')

    elif any(k in q for k in ['purchase', 'intent', 'buy']):
        counts = df.purchase_intent.value_counts(dropna=False)

        answer = (
            f'Purchase intent distribution across {total} responses: '
            f'{counts.to_dict()}.'
        )
        evidence = df.groupby('purchase_intent').agg(
            responses=('respondent_id', 'count'),
            satisfaction=('satisfaction', 'mean')
        ).round(2).reset_index().to_dict('records')

    elif any(k in q for k in ['age', 'demographic', 'young', 'older']):
        df['age_group'] = pd.cut(
            df.age,
            bins=[0, 24, 34, 44, 54, 120],
            labels=['18-24', '25-34', '35-44', '45-54', '55+']
        )

        agg = df.groupby('age_group', observed=False).agg(
            responses=('respondent_id', 'count'),
            satisfaction=('satisfaction', 'mean')
        ).round(2)

        answer = 'Age-group breakdown of responses and average satisfaction.'
        evidence = agg.reset_index().to_dict('records')

    else:
        avg = df.satisfaction.mean()
        flagged = int((df.risk_score >= 35).sum())
        dominant = df.theme.value_counts().index[0]

        answer = (
            f'The dataset contains {total} responses, average satisfaction '
            f'of {avg:.2f}/5, {flagged} responses flagged for review '
            f'(risk ≥ 35), and {dominant} is the most common feedback theme. '
            f'Try asking about brands, regions, themes, sentiment, purchase intent, '
            f'completion time, age groups or response quality.'
        )

    return {
        'answer': answer,
        'evidence': evidence,
        'mode': 'local analytics (API-key-free)'
    }
# Optional module: external LLM synthesis. Install openai and configure OPENAI_API_KEY to enable.
@app.post('/api/ask_llm')
def ask_llm(payload:dict):
    key=os.getenv('OPENAI_API_KEY')
    if not key: raise HTTPException(503,'Optional LLM module is not configured. Set OPENAI_API_KEY on the backend.')
    try:
        from openai import OpenAI
    except ImportError: raise HTTPException(503,'Install optional dependency with pip install -r requirements-ai.txt')
    q=str(payload.get('question','')).strip()
    if not q: raise HTTPException(400,'Enter a question')
    df=current_df
    context={'records':len(df),'avg_satisfaction':round(float(df.satisfaction.mean()),2),'risk_count':int((df.risk_score>=35).sum()),'brand':df.groupby('brand').satisfaction.mean().round(2).to_dict(),'themes':df.theme.value_counts().to_dict(),'negative_examples':df[df.sentiment=='Negative'].feedback.head(8).tolist()}
    client=OpenAI(api_key=key)
    response=client.chat.completions.create(model=os.getenv('OPENAI_MODEL','gpt-4o-mini'),messages=[{'role':'system','content':'You are a cautious market research analyst. Use only the supplied context. Explicitly distinguish calculated facts from interpretation. Never claim the context proves respondent fraud. Cite figures from the context inline. If evidence is insufficient, say so.'},{'role':'user','content':f'Question: {q}\nDataset context: {context}'}],temperature=0.2)
    return {'answer':response.choices[0].message.content,'evidence':context,'mode':'optional LLM synthesis'}

@app.get("/api/benchmark")
def get_benchmark():
    import json
    from pathlib import Path

    file_path = Path(__file__).parent / "benchmark_results.json"

    if not file_path.exists():
        return {"error": "Run benchmark.py first"}

    with open(file_path, "r") as f:
        return json.load(f)


# Persistent dataset restoration
UPLOAD_DATA = BASE / 'data' / 'current_upload.csv'

if UPLOAD_DATA.exists():
    current_df = prepare(pd.read_csv(UPLOAD_DATA))

@app.get('/api/export')
def export_csv():
    if current_df.empty:
        raise HTTPException(400, 'No dataset available')

    output = io.StringIO()
    current_df.to_csv(output, index=False)
    output.seek(0)

    return StreamingResponse(
        iter([output.getvalue()]),
        media_type='text/csv',
        headers={'Content-Disposition': 'attachment; filename=mirador_research_export.csv'}
    )

@app.get('/api/report')
def research_report():
    if current_df.empty:
        raise HTTPException(400, 'No dataset loaded')

    df = current_df

    brand_stats = df.groupby('brand').satisfaction.mean().round(2)
    sentiment_counts = df.sentiment.value_counts()
    theme_counts = df.theme.value_counts()
    region_counts = df.region.value_counts()
    flagged = int((df.risk_score >= 35).sum())

    html = f"""
    <html>
    <head>
    <title>MIRADOR Research Report</title>
    <style>
    body{{font-family:Arial,sans-serif;max-width:900px;margin:50px auto;color:#222;padding:20px}}
    h1{{font-size:32px}} h2{{margin-top:35px;border-bottom:1px solid #ddd;padding-bottom:8px}}
    table{{width:100%;border-collapse:collapse;margin-top:15px}}
    th,td{{padding:12px;border-bottom:1px solid #ddd;text-align:left}}
    th{{background:#f4f4f4}}
    .metric{{display:inline-block;padding:20px;background:#f4f4f4;margin:8px;border-radius:8px}}
    </style>
    </head>
    <body>
    <h1>MIRADOR | Research Intelligence</h1>
    <p>Automated survey analysis report</p>

    <h2>Overview</h2>
    <div class="metric">Responses: <b>{len(df)}</b></div>
    <div class="metric">Average satisfaction: <b>{df.satisfaction.mean():.2f}/5</b></div>
    <div class="metric">Flagged for review: <b>{flagged}</b></div>

    <h2>Brand comparison</h2>
    <table><tr><th>Brand</th><th>Responses</th><th>Average satisfaction</th></tr>
    {''.join(f'<tr><td>{b}</td><td>{int((df.brand==b).sum())}</td><td>{s}/5</td></tr>' for b,s in brand_stats.items())}
    </table>

    <h2>Sentiment distribution</h2>
    <table><tr><th>Sentiment</th><th>Count</th></tr>
    {''.join(f'<tr><td>{k}</td><td>{v}</td></tr>' for k,v in sentiment_counts.items())}
    </table>

    <h2>Feedback themes</h2>
    <table><tr><th>Theme</th><th>Count</th></tr>
    {''.join(f'<tr><td>{k}</td><td>{v}</td></tr>' for k,v in theme_counts.items())}
    </table>

    <h2>Regional distribution</h2>
    <table><tr><th>Region</th><th>Count</th></tr>
    {''.join(f'<tr><td>{k}</td><td>{v}</td></tr>' for k,v in region_counts.items())}
    </table>

    <p><small>Risk scores are screening indicators, not proof of fraudulent responses.
    Sentiment and themes use baseline automated classification.</small></p>
    </body></html>
    """

    return StreamingResponse(
        iter([html]),
        media_type='text/html',
        headers={'Content-Disposition':'attachment; filename=MIRADOR-report.html'}
    )