"""Educational score-range validation, not a bureau integration."""
import re

MIN_SCORE = 300
MAX_SCORE = 900
OFFICIAL_URL = 'https://www.cibil.com/freecibilscore'


def check_score(value=None):
    """Validate an optional fictional, manually entered CIBIL score."""
    base = {'bureau_verified': False, 'source': 'manual_demo',
            'used_for_prediction': False}
    if value is None or value == '':
        return dict(base, status='not_provided', score=None,
                    message='No sample score entered. Bureau verification has not been performed.')
    if isinstance(value, bool) or not isinstance(value, (str, int)):
        raise ValueError('Enter a whole-number sample CIBIL score from 300 to 900.')
    if not re.fullmatch(r'[0-9]{3}', str(value)):
        raise ValueError('Enter a whole-number sample CIBIL score from 300 to 900.')
    score = int(value)
    if not MIN_SCORE <= score <= MAX_SCORE:
        raise ValueError('Enter a whole-number sample CIBIL score from 300 to 900.')
    return dict(base, status='valid_range', score=score,
                message='Score is within the valid numerical range. It has not been verified with CIBIL.')
