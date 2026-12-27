from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    model_validator,
)


YesNo = Literal["Yes", "No"]

InternetOption = Literal[
    "Yes",
    "No",
    "No internet service",
]


class CustomerInput(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        allow_inf_nan=False,
    )

    customerID: str | None = None

    gender: Literal["Male", "Female"]

    SeniorCitizen: Literal[0, 1]

    Partner: YesNo

    Dependents: YesNo

    tenure: int = Field(ge=0)

    PhoneService: YesNo

    MultipleLines: Literal[
        "Yes",
        "No",
        "No phone service",
    ]

    InternetService: Literal[
        "DSL",
        "Fiber optic",
        "No",
    ]

    OnlineSecurity: InternetOption

    OnlineBackup: InternetOption

    DeviceProtection: InternetOption

    TechSupport: InternetOption

    StreamingTV: InternetOption

    StreamingMovies: InternetOption

    Contract: Literal[
        "Month-to-month",
        "One year",
        "Two year",
    ]

    PaperlessBilling: YesNo

    PaymentMethod: Literal[
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ]

    MonthlyCharges: float = Field(ge=0)

    TotalCharges: float = Field(ge=0)

    @model_validator(mode="after")
    def validate_service_consistency(self):

        if (
            self.PhoneService == "No"
            and self.MultipleLines != "No phone service"
        ):
            raise ValueError(
                "Customers without phone service "
                "cannot have multiple lines."
            )

        if (
            self.PhoneService == "Yes"
            and self.MultipleLines == "No phone service"
        ):
            raise ValueError(
                "Invalid MultipleLines value."
            )

        internet_features = [
            self.OnlineSecurity,
            self.OnlineBackup,
            self.DeviceProtection,
            self.TechSupport,
            self.StreamingTV,
            self.StreamingMovies,
        ]

        if self.InternetService == "No":

            if any(
                value != "No internet service"
                for value in internet_features
            ):
                raise ValueError(
                    "Internet-dependent services must "
                    "be unavailable when InternetService is No."
                )

        elif any(
            value == "No internet service"
            for value in internet_features
        ):
            raise ValueError(
                "Invalid internet service configuration."
            )

        return self


class ExplanationItem(BaseModel):

    feature: str

    value: str

    contribution: float

    direction: str


class PredictionResponse(BaseModel):

    customerID: str | None = None

    churn_probability: float

    prediction: int

    classification: str

    threshold: float

    model_name: str

    explanations: list[ExplanationItem] = Field(
        default_factory=list
    )


class BatchPredictionRequest(BaseModel):

    customers: list[CustomerInput] = Field(
        min_length=1,
        max_length=500,
    )


class BatchPredictionResponse(BaseModel):

    total_customers: int

    predicted_churn: int

    predictions: list[PredictionResponse]