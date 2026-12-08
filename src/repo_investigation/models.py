from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, model_validator


class StrictModel(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
    )


class FindingSeverity(StrEnum):
    CRITICAL = "critical"
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"
    INFORMATIONAL = "informational"


class Confidence(StrEnum):
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


class EvidenceReference(StrictModel):
    file: str = Field(min_length=1)
    start_line: int = Field(ge=1)
    end_line: int = Field(ge=1)

    @model_validator(mode="after")
    def validate_range(self):
        if self.end_line < self.start_line:
            raise ValueError("end_line must be >= start_line")

        if self.end_line - self.start_line + 1 > 200:
            raise ValueError("Evidence range cannot exceed 200 lines")

        return self


class Finding(StrictModel):
    title: str = Field(min_length=1, max_length=200)
    severity: FindingSeverity
    observed_fact: str = Field(min_length=1)
    analysis: str = Field(min_length=1)
    confidence: Confidence
    evidence: list[EvidenceReference] = Field(min_length=1)


class InvestigationReport(StrictModel):
    summary: str = Field(min_length=1)
    findings: list[Finding] = Field(default_factory=list)
    caveats: list[str] = Field(default_factory=list)
