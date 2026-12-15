# LoanLens — Loan Eligibility Prediction

An educational machine-learning web application by Vishal Joshi. A responsive HTML/CSS/JavaScript frontend is integrated with the original trained linear Support Vector Machine through a FastAPI backend. The application shows the historical model's binary class and an independent mathematical sanity check, not a real lending decision.

Live Demo:https://loanlens-zv6z.onrender.com/

## Version 3: CIBIL score range check

The optional CIBIL score field accepts fictional whole numbers from 300 to 900, with a Check range button and a server-rendered score display. It validates format and range only; it does not query TransUnion CIBIL, retrieve a credit report or verify that a score is genuine. The original model was not trained on CIBIL scores, so the optional field does not influence its prediction or the existing sanity check. No PAN, Aadhaar, phone, OTP, credit report or other identifier is collected. The demo does not persist the submitted score.

For a genuine score, users can independently visit https://www.cibil.com/freecibilscore. A real bureau integration would require a separate authorized commercial arrangement, valid user consent, appropriate security and privacy controls, and documented API credentials; none are included.

API: POST `/api/cibil/check` with JSON `{"CIBIL_Score":750}`. The response includes `score`, `status: "valid_range"`, `bureau_verified: false`, and `used_for_prediction: false`. Missing or empty scores yield `not_provided`; invalid values return HTTP 422. POST `/api/predict` accepts the same optional field and includes a `cibil_check` object in its response. Existing requests without the optional score continue to work.

## Version 2: prediction issue fixed at the demo layer

The original SVM weights increase its score when loan amount increases and decrease its score when co-applicant income increases (holding other inputs fixed). This follows directly from its saved coefficients, not a form mapping error. Because the original training CSV is not available, the included model is unchanged and no new accuracy is claimed.

A separate principal-only review check now abstains from displaying an approval/rejection as the final demo outcome if combined income is zero or monthly principal alone equals/exceeds combined monthly income. The raw ML prediction remains visible. This simple check is not a lending rule, a full affordability calculation, an interest-bearing EMI or a substitute for model retraining. It assumes the original dataset specifies monthly income and loan amounts in thousands of the same monetary unit, as the form indicates. API consumers must handle `prediction: null` and `status: "review"`.

To retrain on the genuine dataset:

```powershell
python -m pip install -r requirements-train.txt
python train_model.py train_machine.csv
```

The script uses a stratified train/test split, scales features in a pipeline, adjusts class weights, tunes C using stratified cross-validation on training data, and reports accuracy, balanced accuracy, confusion matrix, precision, recall and F1 on the held-out split. It excludes marital status, education, dependents, self-employment and property area from the candidate model and adds combined income and principal-to-income features. This does not establish fairness or lending suitability. It writes `model/retrained_candidate.json` without changing the historical model. After separately reviewing the results, back up `model/svm_linear.json` and copy the candidate to that filename to use it in the educational application. Restart the server. The regression tests are for the bundled historical model plus review check; rerun and update expected raw classes after retraining rather than claiming they are unchanged.

## Render deployment

Replace the project files in your GitHub repository (keep your existing Render service). Set the Build Command to `pip install -r requirements.txt`, and Start Command to `uvicorn main:app --host 0.0.0.0 --port $PORT`. Deploy the latest commit. Confirm `/health` and test the fictional low-income high-loan case; it should show Needs review. The Render service has not been updated by this ZIP.

## Quick start (Windows)

Install Python 3.11–3.13 from python.org. Extract the ZIP, open the `Loan_Eligibility_Updated` folder in VS Code, and open its terminal. Run:

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe main.py
```

Open **http://127.0.0.1:8000** in your browser. Click **Load example**, then **Predict eligibility**. Press Ctrl+C in the terminal to stop the server. For convenience, `run_windows.bat` performs these steps automatically. Internet access is needed to install dependencies, not for model inference. If port 8000 is occupied, use `python -m uvicorn main:app --port 8001` from the activated environment and open port 8001.

### macOS / Linux

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python main.py
```

## Features

- Responsive frontend, form validation, example autofill, clear form, and predicted-class output.
- Ten inputs with explicit categorical encoding and numeric bounds.
- FastAPI server-rendered form and JSON prediction endpoint with interactive API documentation at `/docs`.
- Portable original SVM parameters; no pickle loading or scikit-learn installation at runtime.
- No database or applicant record storage. Use fictional inputs only.

## Project structure

```text
Loan_Eligibility_Updated/
  main.py                      # FastAPI web server
  predictor.py                 # Input validation and SVM inference
  model/svm_linear.json        # Original trained weights and intercept
  templates/index.html         # Responsive frontend
  static/style.css
  static/app.js
  tests/test_app.py
  requirements.txt
  requirements-dev.txt
  run_windows.bat
  original/
    Loan_Eligibility_Prediction.ipynb
    svmp.pkl
    main_flask.py
    README.md
```

## Model and data

The uploaded notebook shows 614 source rows, 523 after preprocessing, and an SVM test split of 105 rows. Its recorded SVM test accuracy is 79.05% (approximately 80%); the training accuracy is 76.56%. These are historical notebook outputs, not newly reproduced metrics. The supplied original pickle records scikit-learn 0.24.2 and 10 features. Its fitted binary linear SVM was converted to JSON by calculating `weights = dual_coef_ @ support_vectors_` and preserving the fitted intercept. Inference evaluates `weights · x + intercept`, with the nonnegative decision assigned class 1. No retraining or substitute classifier was used for the bundled model. The new review check is applied independently. The conversion matched the reconstructed original SVC's classifications on 10,002 synthetic/sample vectors in the development environment (scikit-learn 1.8.0); that is a compatibility check, not accuracy against known labels. The original files remain in `original/` for reference. The notebook has inconsistent historical cells and refers to `train_machine.csv` and `test_machine.csv`, which were not uploaded; retraining and historical accuracy reproduction therefore cannot be performed on the supplied data; a reproducible training script is included. Do not execute untrusted pickle files.

### Feature order and encoding

| Feature | Accepted values |
|---|---|
| Married | 0 = No, 1 = Yes |
| Dependents | 0, 1, 2, 4 = 3+ (original encoding) |
| Education | 0 = Not Graduate, 1 = Graduate |
| Self_Employed | 0 = No, 1 = Yes |
| ApplicantIncome | Monthly income, original dataset units |
| CoapplicantIncome | Monthly income, original dataset units; 0 if none |
| LoanAmount | Amount in thousands of original dataset monetary units |
| Loan_Amount_Term | Months |
| Credit_History | 0 = no satisfactory history, 1 = satisfactory history |
| Property_Area | 0 = Rural, 1 = Semiurban, 2 = Urban |

The original dataset currency is not confirmed in the supplied files; the form does not assume INR or USD. Gender was excluded in notebook training and is not a form input. Class 0 = predicted not approved; class 1 = predicted approved. SVC probability estimation was disabled, so no approval probability is displayed.

## API example

POST JSON to `http://127.0.0.1:8000/api/predict` (or use `/docs`):

```json
{
  "Married": 1, "Dependents": 1, "Education": 1, "Self_Employed": 0,
  "ApplicantIncome": 4583, "CoapplicantIncome": 1508, "LoanAmount": 128,
  "Loan_Amount_Term": 360, "Credit_History": 1, "Property_Area": 0
}
```

Example response (additional cibil_check object omitted for brevity):

```json
{"prediction": 1, "model_prediction": 1, "label": "Likely approved", "status": "approved", "review_reason": null, "combined_monthly_income": 6091.0, "monthly_principal_only": 355.56, "principal_income_ratio": 0.0584, "educational_demo": true}
```

Invalid inputs return HTTP 422. `GET /health` checks service availability.

## Tests

```bash
python -m pip install -r requirements-dev.txt
python -m unittest discover -s tests -v
```

The development tests cover the homepage, assets, health and documentation routes, both predicted classes, form and API validation, exact feature order, and invalid inputs.

## Limitations and responsible use

This is an educational demonstration of a historical classifier, not a financial product. It uses potentially bias-sensitive features such as marital status and education. Fairness, calibration, contemporary validity and out-of-distribution behavior have not been validated. Do not use it to screen applicants, approve or deny loans, or make actual credit decisions. Do not enter personal identifiers or real applicant details. The server listens on localhost by default. Public deployment requires a separate security, privacy and fairness review. GitHub Pages cannot run a Python backend; host the application on a Python-capable service if a live deployment is needed.

## Author

Vishal Joshi · [GitHub](https://github.com/vjvishal98)
