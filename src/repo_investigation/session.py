from datetime import UTC, datetime
from enum import StrEnum
from threading import RLock
from uuid import uuid4


class SessionStatus(StrEnum):
    CREATED = "created"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    LIMIT_REACHED = "limit_reached"


class InvestigationSession:
    def __init__(self, task: str):
        self.id = str(uuid4())
        self.task = task
        self.status = SessionStatus.CREATED
        self.created_at = datetime.now(UTC)
        self.completed_at = None
        self.events: list[dict] = []

    def record(self, event_type: str, **details) -> None:
        self.events.append(
            {
                "timestamp": datetime.now(UTC).isoformat(),
                "type": event_type,
                "details": details,
            }
        )

    def start(self) -> None:
        self.status = SessionStatus.RUNNING
        self.record("session_started")

    def complete(self) -> None:
        self.status = SessionStatus.COMPLETED
        self.completed_at = datetime.now(UTC)
        self.record("session_completed")

    def fail(self, reason: str) -> None:
        self.status = SessionStatus.FAILED
        self.completed_at = datetime.now(UTC)
        self.record("session_failed", reason=reason)

    def limit_reached(self) -> None:
        self.status = SessionStatus.LIMIT_REACHED
        self.completed_at = datetime.now(UTC)
        self.record("iteration_limit_reached")

    def snapshot(self) -> dict:
        return {
            "id": self.id,
            "task": self.task,
            "status": self.status.value,
            "created_at": self.created_at.isoformat(),
            "completed_at": (
                self.completed_at.isoformat() if self.completed_at else None
            ),
            "events": list(self.events),
        }


class SessionStore:
    def __init__(self):
        self._sessions: dict[str, InvestigationSession] = {}
        self._lock = RLock()

    def create(self, task: str) -> InvestigationSession:
        session = InvestigationSession(task)

        with self._lock:
            self._sessions[session.id] = session

        return session

    def get(self, session_id: str) -> InvestigationSession | None:
        with self._lock:
            return self._sessions.get(session_id)

    def list_sessions(self) -> list[dict]:
        with self._lock:
            return [session.snapshot() for session in self._sessions.values()]
