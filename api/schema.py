from pydantic import BaseModel, ConfigDict, Field



class LoanApplication(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)


    ID: float | None = None
    year: float | None = None
    loan_limit: str | None = None
    Gender: str | None = None
    approv_in_adv: str | None = None
    loan_type: str | None = None
    loan_purpose: str | None = None
    Credit_Worthiness: str | None = None
    open_credit: str | None = None
    business_or_commercial: str | None = None
    loan_amount: float | None = None
    rate_of_interest: float | None = None
    Interest_rate_spread: float | None = None
    Upfront_charges: float | None = None
    term: float | None = None
    Neg_ammortization: str | None = None
    interest_only: str | None = None
    lump_sum_payment: str | None = None
    property_value: float | None = None
    construction_type: str | None = None
    occupancy_type: str | None = None
    Secured_by: str | None = None
    total_units: str | None = None
    income: float | None = None
    credit_type: str | None = None
    Credit_Score: float | None = None
    co_applicant_credit_type: str | None = Field(default=None, alias="co-applicant_credit_type")
    age: str | None = None
    submission_of_application: str | None = None
    LTV: float | None = None
    Region: str | None = None
    Security_Type: str | None = None
    dtir1: float | None = None


class PredictionOut(BaseModel):
    default_probability: float
    prediction: int
