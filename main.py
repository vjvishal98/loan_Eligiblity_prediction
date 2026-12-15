"""Run with python main.py. No pickle is deserialized at runtime."""
from pathlib import Path
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from predictor import OPTIONS, InputError, predict, MODEL

from cibil import check_score, OFFICIAL_URL

ROOT = Path(__file__).resolve().parent
app = FastAPI(title='LoanLens | Loan Eligibility Demo', version='3.0.0')
app.mount('/static', StaticFiles(directory=ROOT/'static'), name='static')
templates = Jinja2Templates(directory=ROOT/'templates')

def page(request, values=None, errors=None, result=None, status=200):
    return templates.TemplateResponse(request=request, name='index.html', context={'options':OPTIONS,'values':values or {},'errors':errors or {},'result':result,'model':MODEL,'cibil_url':OFFICIAL_URL}, status_code=status, headers={'Cache-Control':'no-store'})

@app.get('/', response_class=HTMLResponse)
def home(request: Request):
    return page(request)

@app.post('/predict', response_class=HTMLResponse)
async def form_predict(request: Request):
    form = await request.form(max_fields=20)
    values = dict(form)
    try:
        return page(request, values=values, result=predict(values))
    except InputError as exc:
        return page(request, values=values, errors=exc.errors, status=422)

@app.post('/api/predict')
def api_predict(values: dict):
    try:
        return JSONResponse(predict(values), headers={'Cache-Control':'no-store'})
    except InputError as exc:
        return JSONResponse({'errors':exc.errors}, status_code=422)

@app.post('/api/cibil/check')
def cibil_check(values: dict):
    try:
        return JSONResponse(check_score(values.get('CIBIL_Score')), headers={'Cache-Control':'no-store'})
    except ValueError as exc:
        return JSONResponse({'errors': {'CIBIL_Score': str(exc)}}, status_code=422,
                            headers={'Cache-Control':'no-store'})

@app.get('/health')
def health():
    return {'status':'ok','model':MODEL['algorithm'],'affordability_sanity_check':True,'cibil_check':'manual_range_validation_only'}

if __name__ == '__main__':
    import uvicorn
    uvicorn.run(app, host='127.0.0.1', port=8000)
