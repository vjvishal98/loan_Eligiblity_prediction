"""Inference using the exact linear decision function of the supplied SVC."""
import json
import math
from pathlib import Path
from cibil import check_score

MODEL = json.loads((Path(__file__).resolve().parent / 'model' / 'svm_linear.json').read_text())
INPUT_ORDER = ('Married','Dependents','Education','Self_Employed','ApplicantIncome','CoapplicantIncome','LoanAmount','Loan_Amount_Term','Credit_History','Property_Area')
OPTIONS = {
    'Married': {'0': 'No', '1': 'Yes'},
    'Dependents': {'0': '0', '1': '1', '2': '2', '4': '3+'},
    'Education': {'0': 'Not graduate', '1': 'Graduate'},
    'Self_Employed': {'0': 'No', '1': 'Yes'},
    'Credit_History': {'0': 'No satisfactory credit history', '1': 'Satisfactory credit history'},
    'Property_Area': {'0': 'Rural', '1': 'Semiurban', '2': 'Urban'},
}
LIMITS = {'ApplicantIncome': (0, 100000000), 'CoapplicantIncome': (0, 100000000),
          'LoanAmount': (0.001, 10000000), 'Loan_Amount_Term': (1, 600)}
LABELS = {'Married':'Marital status','Dependents':'Dependents','Education':'Education','Self_Employed':'Self-employed','ApplicantIncome':'Applicant income','CoapplicantIncome':'Co-applicant income','LoanAmount':'Loan amount','Loan_Amount_Term':'Loan term','Credit_History':'Credit history','Property_Area':'Property area'}

class InputError(ValueError):
    def __init__(self, errors):
        self.errors = errors
        super().__init__('Please correct the highlighted fields.')


def encode(values):
    errors, encoded = {}, []
    for key in INPUT_ORDER:
        raw = values.get(key)
        if key in OPTIONS:
            if str(raw) not in OPTIONS[key]:
                errors[key] = f'Select a valid {LABELS[key].lower()} option.'
            else:
                encoded.append(float(raw))
        else:
            lo, hi = LIMITS[key]
            try:
                if isinstance(raw, bool): raise ValueError()
                v = float(raw)
                if not math.isfinite(v) or not lo <= v <= hi or (key == 'Loan_Amount_Term' and not v.is_integer()): raise ValueError()
                encoded.append(v)
            except (ValueError, TypeError, OverflowError):
                errors[key] = f'Enter a valid {LABELS[key].lower()} ({lo:g}–{hi:g}).'
    if errors: raise InputError(errors)
    return encoded


def financial_features(v):
    income = v['ApplicantIncome'] + v['CoapplicantIncome']
    principal_per_month = v['LoanAmount'] * 1000 / v['Loan_Amount_Term']
    return {
        'combined_income': income,
        'loan_principal': v['LoanAmount'] * 1000,
        'term_months': v['Loan_Amount_Term'],
        'credit_history': v['Credit_History'],
        'principal_income_ratio': principal_per_month / max(income, 1),
    }


def predict(values):
    encoded = encode(values)
    try:
        cibil = check_score(values.get("CIBIL_Score"))
    except ValueError as exc:
        raise InputError({"CIBIL_Score": str(exc)}) from exc
    v = dict(zip(INPUT_ORDER, encoded))
    f = financial_features(v)
    if MODEL.get('feature_schema') == 'financial_v1':
        x = [f[k] for k in MODEL['feature_order']]
    else:
        x = [v[k] for k in MODEL['feature_order']]
    score = math.fsum(w*t for w,t in zip(MODEL['weights'], x)) + MODEL['intercept']
    raw = int(score >= 0)
    income = f['combined_income']
    principal = f['loan_principal'] / f['term_months']
    ratio = principal / income if income > 0 else None
    # A mathematical sanity check, NOT a credit policy or an estimated EMI.
    impossible = income <= 0 or principal >= income
    reason = (
        'Combined monthly income is zero.' if income <= 0 else
        'Monthly principal alone equals or exceeds combined monthly income, before interest and expenses.'
        if impossible else None
    )
    prediction = None if impossible else raw
    return {
        'prediction': prediction,
        'model_prediction': raw,
        'label': 'Needs review' if impossible else ('Likely approved' if raw else 'Likely not approved'),
        'status': 'review' if impossible else ('approved' if raw else 'not_approved'),
        'review_reason': reason,
        'combined_monthly_income': income,
        'monthly_principal_only': round(principal, 2),
        'principal_income_ratio': round(ratio, 4) if ratio is not None else None,
        'cibil_check': cibil,
        'educational_demo': True,
    }
