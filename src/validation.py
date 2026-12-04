"""
Input rules of the service (FR-14), in ONE place, used by predict() and by the AWS Lambda function.
Plain Python only (no pandas, no scikit-learn), so the Lambda package stays small.
"""


def validate_input(subject, body):
    """
    body must be text with at least one non-space character; subject may be empty or None.
    Returns (subject, body) as strings. Raises ValueError with a clear message otherwise.
    """
    if not isinstance(body, str):
        raise ValueError("body must be text.")
    if body.strip() == "":
        raise ValueError("body is empty: send the text of the ticket.")
    if subject is None:
        subject = ""
    if not isinstance(subject, str):
        raise ValueError("subject must be text (or empty).")
    return subject, body
