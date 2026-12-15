"""Offline retraining: python train_model.py train_machine.csv

Requires original labeled data. Never trains on fictional samples or notebook metrics.
The exported JSON is compatible with the demo's runtime (no pickle needed).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold, GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

FEATURES = ['combined_income', 'loan_principal', 'term_months',
            'credit_history', 'principal_income_ratio']


def train(csv, output):
    df = pd.read_csv(csv)
    columns = ['ApplicantIncome', 'CoapplicantIncome', 'LoanAmount',
               'Loan_Amount_Term', 'Credit_History', 'Loan_Status']
    df = df[columns].copy()
    for col in columns[:-1]:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    df['Loan_Status'] = df['Loan_Status'].map({'Y': 1, 'N': 0, 1: 1, 0: 0, '1': 1, '0': 0})
    df = df.replace([np.inf, -np.inf], np.nan).dropna()
    df = df[(df.ApplicantIncome >= 0) & (df.CoapplicantIncome >= 0) &
            (df.LoanAmount > 0) & (df.Loan_Amount_Term > 0) &
            df.Credit_History.isin([0, 1])]
    income = df.ApplicantIncome + df.CoapplicantIncome
    principal = df.LoanAmount * 1000
    X = pd.DataFrame({'combined_income': income, 'loan_principal': principal,
                      'term_months': df.Loan_Amount_Term,
                      'credit_history': df.Credit_History,
                      'principal_income_ratio': principal / df.Loan_Amount_Term / income.clip(lower=1)})
    y = df.Loan_Status.astype(int)
    if y.nunique() != 2 or y.value_counts().min() < 10:
        raise ValueError('Provide genuine labeled training data with at least 10 examples per class.')
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=.2, random_state=42, stratify=y)
    folds = min(5, int(y_train.value_counts().min()))
    pipeline = Pipeline([('scale', StandardScaler()), ('model', LinearSVC(class_weight='balanced', max_iter=20000, random_state=42))])
    search = GridSearchCV(pipeline, {'model__C': [.01, .1, 1, 10]}, scoring='balanced_accuracy',
                          cv=StratifiedKFold(folds, shuffle=True, random_state=42))
    search.fit(X_train, y_train)
    best = search.best_estimator_
    predicted = best.predict(X_test)
    metrics = {'accuracy': float(accuracy_score(y_test, predicted)),
               'balanced_accuracy': float(balanced_accuracy_score(y_test, predicted)),
               'confusion_matrix': confusion_matrix(y_test, predicted, labels=[0, 1]).tolist(),
               'classification_report': classification_report(y_test, predicted, labels=[0, 1], output_dict=True, zero_division=0),
               'training_rows': len(X_train), 'test_rows': len(X_test),
               'cross_validation_balanced_accuracy': float(search.best_score_)}
    scaler, clf = best.named_steps['scale'], best.named_steps['model']
    weights = clf.coef_[0] / scaler.scale_
    intercept = float(clf.intercept_[0] - weights @ scaler.mean_)
    exported = (X_test.to_numpy() @ weights + intercept >= 0).astype(int)
    if not np.array_equal(exported, predicted):
        raise RuntimeError('Portable inference verification failed; model not saved.')
    artifact = {'algorithm': 'Balanced scaled SVM', 'feature_schema': 'financial_v1',
                'feature_order': FEATURES, 'weights': weights.tolist(), 'intercept': intercept,
                'classes': [0, 1], 'metrics': metrics}
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(artifact, indent=2))
    print(json.dumps(metrics, indent=2))
    print(f'Saved {output}. Review test and fairness results before using it in the educational app.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('csv', help='Original CSV with Loan_Status labels')
    parser.add_argument('--output', default='model/retrained_candidate.json',
                        help='Candidate model output; original model is not overwritten by default')
    args = parser.parse_args()
    train(args.csv, args.output)
