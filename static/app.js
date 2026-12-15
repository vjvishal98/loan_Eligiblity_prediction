const form = document.getElementById('loan-form');
const example = {Married:'1',Dependents:'1',Education:'1',Self_Employed:'0',ApplicantIncome:'4583',CoapplicantIncome:'1508',LoanAmount:'128',Loan_Amount_Term:'360',Credit_History:'1',Property_Area:'0',CIBIL_Score:'750'};
document.getElementById('example').addEventListener('click', () => {
  for (const [key,value] of Object.entries(example)) form.elements.namedItem(key).value=value;
  checkVersion++;
  scoreStatus.className = 'cibil-live';
  document.getElementById('cibil-live').textContent = 'Sample score loaded; select Check range to validate it.';
  form.elements.namedItem('Married').focus();
});
if (document.querySelector('.result-box.positive, .result-box.negative, .result-box.review') && matchMedia('(max-width: 800px)').matches) {
  document.getElementById('result').scrollIntoView({block:'start'});
}

const scoreInput = document.getElementById('CIBIL_Score');
const scoreButton = document.getElementById('check-cibil');
const scoreStatus = document.getElementById('cibil-live');
let checkVersion = 0;
scoreInput.addEventListener('input', () => {
  checkVersion++;
  scoreStatus.className = 'cibil-live';
  scoreStatus.textContent = 'Score changed. Select Check range to validate.';
});
scoreButton.addEventListener('click', async () => {
  const version = ++checkVersion;
  scoreButton.disabled = true;
  try {
    if (!scoreInput.value || !scoreInput.checkValidity()) {
      scoreStatus.className = 'cibil-live invalid';
      scoreStatus.textContent = 'Enter a whole-number sample score from 300 to 900.';
      return;
    }
    const response = await fetch('/api/cibil/check', {
      method: 'POST', headers: {'Content-Type':'application/json'},
      body: JSON.stringify({CIBIL_Score: scoreInput.value})
    });
    const data = await response.json();
    if (version !== checkVersion) return;
    scoreStatus.className = 'cibil-live ' + (response.ok ? 'valid-range' : 'invalid');
    scoreStatus.textContent = response.ok ? data.score + ' / 900 · Valid range, not bureau verified.' : data.errors.CIBIL_Score;
  } catch {
    if (version === checkVersion) scoreStatus.textContent = 'Score check unavailable. Try again.';
  } finally {
    scoreButton.disabled = false;
  }
});
