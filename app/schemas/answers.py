"""Pydantic models for the question-answering API."""

from decimal import Decimal
from typing import Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, Field, field_validator, model_validator


class AnswerRequest(BaseModel):
    """Public JSON body for asking one saved report a question."""

    question: str = Field(
        min_length=3,
        max_length=1000,
        description="A question about the selected financial report.",
        examples=["What were net sales in fiscal 2025?"],
    )


class ResearchRequest(BaseModel):
    """Compare evidence across a collection of uploaded reports."""

    document_ids: list[str] = Field(min_length=2, max_length=5)
    question: str = Field(min_length=3, max_length=1000)

    @model_validator(mode="after")
    def document_ids_must_be_distinct(self) -> "ResearchRequest":
        """Reject duplicate IDs before comparing reports."""
        if len(set(self.document_ids)) != len(self.document_ids):
            raise ValueError("Choose between two and five different documents.")
        return self


class ImportReportRequest(BaseModel):
    """A direct PDF link and the filing labels supplied by the user."""

    url: str = Field(min_length=8, max_length=2048)
    company_name: str = Field(min_length=1, max_length=160)
    filing_type: str = Field(min_length=1, max_length=80)
    fiscal_year: str = Field(pattern=r"^(19|20)\d{2}$")

    @field_validator("company_name", "filing_type")
    @classmethod
    def trim_metadata(cls, value: str) -> str:
        """Reject whitespace-only company and filing labels."""
        value = value.strip()
        if not value:
            raise ValueError("Company and filing type are required.")
        return value

    @field_validator("url")
    @classmethod
    def require_https_url(cls, value: str) -> str:
        """Require standard HTTPS without embedded credentials."""
        parsed = urlsplit(value)
        if parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password:
            raise ValueError("Enter a public HTTPS link directly to a PDF report.")
        if parsed.port not in (None, 443):
            raise ValueError("Only standard HTTPS links are supported.")
        return value


class DiscoveredFiling(BaseModel):
    """SEC filing details and links for manual source selection."""

    company_name: str
    form: str
    fiscal_year: str | None = None
    filing_date: str
    filing_url: str
    document_url: str


class UpdateDocumentMetadataRequest(BaseModel):
    """User-confirmed labels for a saved report."""

    company_name: str = Field(min_length=1, max_length=160)
    filing_type: str = Field(min_length=1, max_length=80)
    fiscal_year: str = Field(pattern=r"^(19|20)\d{2}$")

    @field_validator("company_name", "filing_type")
    @classmethod
    def trim_metadata(cls, value: str) -> str:
        """Reject whitespace-only company and filing labels."""
        value = value.strip()
        if not value:
            raise ValueError("Company and filing type are required.")
        return value


class ExtractedFinancialRow(BaseModel):
    """Printed amounts and optional percentages keyed by fiscal year."""

    metric: str
    values_by_year: dict[str, str]
    percentages_by_year: dict[str, str] | None = None
    section: str | None = None


class ExtractedFinancialTable(BaseModel):
    """One parsed table with the scope and units available on its page."""

    scope: str | None = None
    page_number: int
    years: list[str]
    unit_context: str | None = None
    rows: list[ExtractedFinancialRow]


class DocumentFinancialTablesResponse(BaseModel):
    """Parsed tables for one report, in physical page order."""

    document_id: str
    filename: str
    tables: list[ExtractedFinancialTable]


class StructuredFinancialFact(BaseModel):
    """One supported financial cell with its printed label and source location."""

    metric: str
    scope: str | None = None
    reported_label: str
    period_label: str
    raw_value: str
    value_type: str
    page_number: int
    table_index: int
    row_index: int
    unit_context: str | None = None
    period_kind: Literal["flow", "point_in_time"] | None = None


class DocumentFinancialFactsResponse(BaseModel):
    """Recognized financial cells with source locations for one report."""

    document_id: str
    filename: str
    facts: list[StructuredFinancialFact]


class MetadataSuggestion(BaseModel):
    """A proposed filing label and the page that supports it."""

    value: str
    page_number: int


class ReportMetadataSuggestions(BaseModel):
    """Unconfirmed filing labels inferred from report text."""

    company_name: MetadataSuggestion | None = None
    filing_type: MetadataSuggestion | None = None
    fiscal_year: MetadataSuggestion | None = None


class SourceExcerpt(BaseModel):
    """Evidence on a physical PDF page, optionally qualified by report."""

    page_number: int = Field(description="One-based physical page number in the PDF.")
    excerpt: str
    document_id: str | None = None
    filename: str | None = None


class FinancialFact(BaseModel):
    """Internal structured value extracted from one positioned table cell."""

    metric: str
    fiscal_year: str
    raw_value: str
    unit: str | None = None
    currency_symbol: str | None = None
    is_percentage: bool = False
    page_number: int | None = None
    unit_context: str | None = None
    period_kind: Literal["flow", "point_in_time"] | None = None
    scope: str | None = None


class AnswerResponse(BaseModel):
    """Public result for one report question, with traceable PDF excerpts."""

    answer: str = Field(description="Answer or abstention text returned to the user.")
    found_evidence: bool = Field(
        description="Whether the application found evidence it accepted for this answer."
    )
    sources: list[SourceExcerpt] = Field(
        description="Supporting excerpts; page numbers are one-based physical PDF pages."
    )
    method: str = Field(
        default="BM25 keyword search; no language model used",
        description="High-level answer path used for this result.",
    )
    financial_facts: list[FinancialFact] = Field(default_factory=list, exclude=True)


class ErrorResponse(BaseModel):
    """Error body returned by FastAPI and the application's HTTP handlers."""

    detail: str = Field(description="Human-readable reason the request could not be completed.")


class FinancialSourceReference(BaseModel):
    """Position of one reported financial value inside a saved report."""

    fact_id: str
    document_id: str
    filename: str
    page_number: int = Field(ge=1)
    table_index: int = Field(ge=1)
    row_index: int = Field(ge=1)
    period_label: str
    value_type: Literal["amount", "percentage"]


class ReportedFinancialValue(BaseModel):
    """A printed value together with the report location it came from."""

    metric: str
    raw_value: str
    unit: str
    source: FinancialSourceReference


class ComparableFinancialValue(BaseModel):
    """Keep a printed figure and its future normalized form side by side."""

    metric: str
    period_label: str
    value_type: Literal["amount", "percentage"]
    raw_value: str
    numeric_value: Decimal
    currency_symbol: str | None = None
    reported_scale: Literal["thousand", "million", "billion"] | None = None
    reported_unit_context: str | None = None
    normalized_value: Decimal | None = None
    normalized_scale: Literal["thousand", "million", "billion"] | None = None
    period_kind: Literal["flow", "point_in_time"] | None = None
    scope: str | None = None
    source: FinancialSourceReference | None = None


class CalculationProvenance(BaseModel):
    """Formula and reported inputs that produced a calculated result."""

    formula: str
    inputs: list[ReportedFinancialValue] = Field(min_length=2)
    result_value: str
    result_unit: str
    display_value: str | None = None
    rounding: str | None = None


class StatementTrend(BaseModel):
    """Display values from the same decimal calculation used in the written answer."""

    metric: str
    earlier_year: str
    later_year: str
    earlier_value: str
    later_value: str
    change: str
    sentence: str
    calculation: CalculationProvenance | None = None
    relative_calculation: CalculationProvenance | None = None


class ClaimDecision(BaseModel):
    """One finding and the evidence or limitation behind its decision."""

    kind: Literal["calculation", "driver"]
    text: str
    status: Literal[
        "supported",
        "unsupported",
        "source_only",
        "retrieval_failed",
        "no_evidence",
        "unavailable",
        "not_disclosed",
    ]
    reason: str
    pages: list[int] = Field(default_factory=list)
    fact_ids: list[str] = Field(default_factory=list)


class StatementReview(BaseModel):
    """Separate comparable figures from qualifications and narrative evidence."""

    trends: list[StatementTrend] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)
    explanation: str | None = None
    explanation_verified: bool = False
    claims: list[ClaimDecision] = Field(default_factory=list)


class ResearchReportAnswer(BaseModel):
    """One report's independent answer within a multi-report request."""

    document_id: str
    filename: str
    company_name: str | None = None
    filing_type: str | None = None
    fiscal_year: str | None = None
    answer: str
    found_evidence: bool
    sources: list[SourceExcerpt]
    method: str
    statement: StatementReview | None = None


class NumericDifference(BaseModel):
    """Exact numeric comparison fields for API clients."""

    metric: str
    fiscal_year: str
    difference_value: str = Field(description="Exact decimal value, serialized as text.")
    unit: str = Field(description="million, thousand, billion, or percentage_points")
    currency_symbol: str | None = None
    direction: str = Field(description="first_higher, second_higher, or equal")
    higher_document_id: str | None = None
    higher_filename: str | None = None


ComparisonBlockReason = Literal[
    "unsupported_period",
    "missing_evidence",
    "unsupported_answer",
    "source_attribution",
    "missing_value",
    "unparseable_value",
    "ambiguous_value",
    "metric_mismatch",
    "currency_mismatch",
    "unit_mismatch",
    "value_type_mismatch",
    "period_mismatch",
    "scope_mismatch",
    "conflicting_filings",
]


class ComparisonBlocker(BaseModel):
    """Explain why a numeric comparison between selected reports was withheld."""

    document_ids: list[str]
    filenames: list[str]
    reason: ComparisonBlockReason
    message: str


class ResearchResponse(AnswerResponse):
    """Combined response plus report-specific evidence and difference."""

    reports: list[ResearchReportAnswer]
    difference: NumericDifference | None = None
    pairwise_differences: list[NumericDifference] = Field(default_factory=list)
    comparison_blockers: list[ComparisonBlocker] = Field(default_factory=list)
    comparison_summary: str | None = None
    conflicts: list["EvidenceConflict"] = Field(default_factory=list)


class EvidenceConflict(BaseModel):
    """Conflicting extracted values for the same company, metric, and period."""

    company_name: str
    metric: str
    fiscal_year: str
    document_ids: list[str]
    filenames: list[str]
    values: list[str]
    unit: str | None = None


class DocumentResponse(BaseModel):
    """Saved report identity, filing labels and proposed metadata."""

    document_id: str
    filename: str
    page_count: int
    message: str
    company_name: str | None = None
    filing_type: str | None = None
    fiscal_year: str | None = None
    source_url: str | None = None
    metadata_suggestions: ReportMetadataSuggestions = Field(
        default_factory=ReportMetadataSuggestions
    )
    metadata_confirmed: bool = False


class DocumentListItem(BaseModel):
    """Lightweight saved-report information; page text stays server-side."""

    document_id: str
    filename: str
    page_count: int
    company_name: str | None = None
    filing_type: str | None = None
    fiscal_year: str | None = None
    source_url: str | None = None
    metadata_confirmed: bool = False
