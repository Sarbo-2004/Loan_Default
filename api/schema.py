from pydantic import BaseModel

class LoanInput(BaseModel):
    loan_amount: float
    income: float
    Credit_Score: int
    LTV: float
    property_value: float
    Upfront_charges: float
    term: int
