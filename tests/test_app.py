import unittest
from fastapi.testclient import TestClient
from main import app
from predictor import encode, predict, InputError

POS = dict(Married='1',Dependents='1',Education='1',Self_Employed='0',ApplicantIncome='4583',CoapplicantIncome='1508',LoanAmount='128',Loan_Amount_Term='360',Credit_History='1',Property_Area='0')
NEG = dict(Married='0',Dependents='0',Education='1',Self_Employed='1',ApplicantIncome='4583',CoapplicantIncome='0',LoanAmount='133',Loan_Amount_Term='360',Credit_History='0',Property_Area='1')

class AppTests(unittest.TestCase):
    def setUp(self): self.client = TestClient(app)
    def test_home_and_assets(self):
        self.assertIn('Applicant details',self.client.get('/').text)
        for path in ['/static/style.css','/static/app.js','/health','/docs']:
            self.assertEqual(self.client.get(path).status_code,200)
    def test_model(self):
        self.assertEqual(encode(POS),[1,1,1,0,4583,1508,128,360,1,0])
        self.assertEqual(predict(POS)['prediction'],1)
        self.assertEqual(predict(NEG)['prediction'],0)
        self.assertEqual(encode(dict(POS,Dependents='4'))[1],4)
    def test_form(self):
        for payload,label in [(POS,'Likely approved'),(NEG,'Likely not approved')]:
            r=self.client.post('/predict',data=payload)
            self.assertEqual(r.status_code,200);self.assertIn(label,r.text)
        r=self.client.post('/predict',data=dict(POS,LoanAmount='-1'));self.assertEqual(r.status_code,422);self.assertIn('valid loan amount',r.text)
    def test_api(self):
        self.assertEqual(self.client.post('/api/predict',json=POS).json()['prediction'],1)
        self.assertEqual(self.client.post('/api/predict',json=NEG).json()['prediction'],0)
        self.assertEqual(self.client.post('/api/predict',json={}).status_code,422)
        for invalid in ['NaN','inf','-1','abc']:
            self.assertEqual(self.client.post('/api/predict',json=dict(POS,ApplicantIncome=invalid)).status_code,422)
    def test_extreme_profiles(self):
        for credit in ('0','1'):
            weak = dict(POS, ApplicantIncome='500', CoapplicantIncome='0', LoanAmount='700', Credit_History=credit)
            result = predict(weak)
            self.assertIsNone(result['prediction'])
            self.assertEqual(result['status'], 'review')
            self.assertEqual(result['model_prediction'], 1)
            self.assertAlmostEqual(result['monthly_principal_only'], 1944.44)
            self.assertEqual(self.client.post('/api/predict', json=weak).json(), result)
            html = self.client.post('/predict', data=weak).text
            self.assertIn('Needs review', html)
            self.assertIn('Raw ML class', html)
        self.assertEqual(predict(dict(POS, Credit_History='0'))['prediction'],0)
        zero = predict(dict(POS, ApplicantIncome='0', CoapplicantIncome='0'))
        self.assertIsNone(zero['prediction'])
        self.assertIsNone(zero['principal_income_ratio'])
        self.assertIsNone(predict(dict(POS, ApplicantIncome='1000', CoapplicantIncome='0', LoanAmount='360'))['prediction'])
    def test_cibil_endpoint_valid(self):
        for score in (300, 750, 900, '750'):
            response = self.client.post('/api/cibil/check', json={'CIBIL_Score':score})
            self.assertEqual(response.status_code, 200)
            check = response.json()
            self.assertEqual(check['score'], int(score))
            self.assertEqual(check['status'], 'valid_range')
            self.assertFalse(check['bureau_verified'])
            self.assertFalse(check['used_for_prediction'])
    def test_cibil_endpoint_invalid(self):
        for score in (299, 901, 750.5, 'abc', True, 'NaN', [], {}, '0750'):
            self.assertEqual(self.client.post('/api/cibil/check',json={'CIBIL_Score':score}).status_code,422)
            self.assertEqual(self.client.post('/api/predict',json=dict(POS,CIBIL_Score=score)).status_code,422)
    def test_optional_cibil(self):
        for score in (None, ''):
            self.assertEqual(self.client.post('/api/cibil/check',json={'CIBIL_Score':score}).json()['status'],'not_provided')
        self.assertEqual(predict(POS)['cibil_check']['status'],'not_provided')
    def test_cibil_form_and_independent_model(self):
        for score in ('300','750','900'):
            result = predict(dict(POS,CIBIL_Score=score))
            self.assertEqual(result['prediction'],predict(POS)['prediction'])
            self.assertEqual(result['model_prediction'],predict(POS)['model_prediction'])
            response = self.client.post('/predict',data=dict(POS,CIBIL_Score=score))
            self.assertEqual(response.status_code,200)
            self.assertIn('Not bureau verified',response.text)
            self.assertIn('https://www.cibil.com/freecibilscore',response.text)
            self.assertIn('value="'+score+'"',response.text)
        response = self.client.post('/predict',data=dict(POS,CIBIL_Score='901'))
        self.assertEqual(response.status_code,422)
        self.assertIn('whole-number sample CIBIL score',response.text)
    def test_field_order(self):
        self.assertEqual(predict(dict(reversed(list(POS.items())))),predict(POS))
    def test_invalid_categories(self):
        with self.assertRaises(InputError): encode(dict(POS,Dependents='3'))
        with self.assertRaises(InputError): encode(dict(POS,Loan_Amount_Term='3.5'))
if __name__=='__main__': unittest.main()
