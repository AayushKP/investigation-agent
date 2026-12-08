import pytest
from pydantic import ValidationError

from repo_investigation.evidence import EvidenceLedger
from repo_investigation.models import (
    Confidence,
    EvidenceReference,
    Finding,
    FindingSeverity,
    InvestigationReport,
)
from repo_investigation.session import (
    SessionStatus,
    SessionStore,
)


def test_evidence_reference_rejects_invalid_range():
    with pytest.raises(ValidationError):
        EvidenceReference(
            file="app.py",
            start_line=10,
            end_line=5,
        )


def test_evidence_reference_rejects_large_range():
    with pytest.raises(ValidationError):
        EvidenceReference(
            file="app.py",
            start_line=1,
            end_line=201,
        )


def test_finding_requires_evidence():
    with pytest.raises(ValidationError):
        Finding(
            title="Plaintext passwords",
            severity=FindingSeverity.HIGH,
            observed_fact="Passwords are stored directly.",
            analysis="Stored credentials could be exposed.",
            confidence=Confidence.HIGH,
            evidence=[],
        )


def test_report_accepts_valid_finding():
    report = InvestigationReport(
        summary="Password storage investigation",
        findings=[
            Finding(
                title="Plaintext password storage",
                severity=FindingSeverity.HIGH,
                observed_fact="The supplied password is stored directly.",
                analysis="This exposes credentials if the data is accessed.",
                confidence=Confidence.HIGH,
                evidence=[
                    EvidenceReference(
                        file="app.py",
                        start_line=5,
                        end_line=5,
                    )
                ],
            )
        ],
        caveats=[],
    )

    assert len(report.findings) == 1


def test_evidence_ledger_rejects_uninspected_lines():
    ledger = EvidenceLedger()
    ledger.record_line("app.py", 5)

    reference = EvidenceReference(
        file="app.py",
        start_line=5,
        end_line=6,
    )

    assert ledger.supports(reference) is False


def test_evidence_ledger_normalizes_windows_paths():
    ledger = EvidenceLedger()
    ledger.record_line(r"src\app.py", 5)

    reference = EvidenceReference(
        file="src/app.py",
        start_line=5,
        end_line=5,
    )

    assert ledger.supports(reference) is True


def test_evidence_ledger_validates_report():
    ledger = EvidenceLedger()
    ledger.record_line("app.py", 5)

    report = InvestigationReport(
        summary="Investigation complete",
        findings=[
            Finding(
                title="Potential issue",
                severity=FindingSeverity.MEDIUM,
                observed_fact="A relevant statement exists.",
                analysis="It may have an impact.",
                confidence=Confidence.MEDIUM,
                evidence=[
                    EvidenceReference(
                        file="app.py",
                        start_line=5,
                        end_line=5,
                    )
                ],
            )
        ],
    )

    assert ledger.validate_report(report) == []


def test_evidence_ledger_reports_unsupported_references():
    ledger = EvidenceLedger()
    ledger.record_line("app.py", 5)

    report = InvestigationReport(
        summary="Investigation complete",
        findings=[
            Finding(
                title="Unsupported claim",
                severity=FindingSeverity.MEDIUM,
                observed_fact="A statement exists.",
                analysis="It may have an impact.",
                confidence=Confidence.MEDIUM,
                evidence=[
                    EvidenceReference(
                        file="app.py",
                        start_line=5,
                        end_line=8,
                    )
                ],
            )
        ],
    )

    unsupported = ledger.validate_report(report)

    assert len(unsupported) == 1
    assert unsupported[0]["file"] == "app.py"


def test_session_lifecycle():
    store = SessionStore()
    session = store.create("Investigate authentication")

    assert session.status == SessionStatus.CREATED

    session.start()
    assert session.status == SessionStatus.RUNNING

    session.record("tool_execution", tool="read_file", ok=True)

    session.complete()
    assert session.status == SessionStatus.COMPLETED
    assert session.completed_at is not None

    snapshot = session.snapshot()

    assert snapshot["task"] == "Investigate authentication"
    assert len(snapshot["events"]) == 3


def test_session_failure():
    store = SessionStore()
    session = store.create("Investigate bug")

    session.start()
    session.fail("RuntimeError")

    assert session.status == SessionStatus.FAILED


def test_session_store_retrieves_sessions():
    store = SessionStore()
    session = store.create("Investigate bug")

    retrieved = store.get(session.id)

    assert retrieved is session
    assert store.get("missing-session") is None
