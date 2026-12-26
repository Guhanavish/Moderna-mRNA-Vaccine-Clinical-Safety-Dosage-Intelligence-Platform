# src/schemas.py
# Strict Pydantic schema enforcing the 5 required ClinicalSafetyReport fields (FR-4.1, FR-4.5).

from typing import List
from pydantic import BaseModel, Field, ConfigDict

REQUIRED_DISCLAIMER = (
    "Student engineering project output — for educational demonstration only, "
    "not real clinical or medical guidance."
)


class ClinicalSafetyReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    Eligible_For_Vaccine: bool = Field(
        ..., description="Whether the patient is eligible given risk and guidelines"
    )
    Recommended_Dose_mg: float = Field(
        ..., description="Recommended dose in mg (e.g., 0.05 mg = 50 mcg), respecting guideline bounds"
    )
    Reasoning_Steps: List[str] = Field(
        ..., min_length=1, description="Ordered, human-readable reasoning steps behind the decision"
    )
    FDA_Safety_Warnings_Cited: List[str] = Field(
        ..., min_length=1, description="Exact guideline snippets the recommendation relies on"
    )
    Disclaimer: str = Field(
        default=REQUIRED_DISCLAIMER,
        min_length=10,
        description="Must always be present in the final report",
    )
