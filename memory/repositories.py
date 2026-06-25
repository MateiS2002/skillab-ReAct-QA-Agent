from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from memory.models import ChatMessage, MemorySession


class MemoryRepository:
    def __init__(self, db: Session):
        self.db = db

    def get_or_create_session(self, session_id: str) -> MemorySession:
        session = self.db.get(MemorySession, session_id)
        if session is not None:
            return session

        session = MemorySession(id=session_id, summary="")
        self.db.add(session)
        self.db.flush()
        return session

    def add_message(self, session_id: str, role: str, content: str) -> ChatMessage:
        self.get_or_create_session(session_id)
        message = ChatMessage(session_id=session_id, role=role, content=content)
        self.db.add(message)
        self.db.flush()
        return message

    def latest_messages(self, session_id: str, limit: int) -> list[ChatMessage]:
        stmt = (
            select(ChatMessage)
            .where(ChatMessage.session_id == session_id)
            .order_by(ChatMessage.id.desc())
            .limit(limit)
        )
        rows = self.db.execute(stmt).scalars().all()
        return list(reversed(rows))

    def unsummarized_messages(self, session_id: str) -> list[ChatMessage]:
        session = self.get_or_create_session(session_id)
        stmt = (
            select(ChatMessage)
            .where(ChatMessage.session_id == session_id)
            .order_by(ChatMessage.id.asc())
        )

        if session.summarized_until_message_id is not None:
            stmt = stmt.where(ChatMessage.id > session.summarized_until_message_id)

        return list(self.db.execute(stmt).scalars().all())

    def update_summary(
        self,
        session_id: str,
        summary: str,
        summarized_until_message_id: int,
    ) -> None:
        session = self.get_or_create_session(session_id)
        session.summary = summary
        session.summarized_until_message_id = summarized_until_message_id
        self.db.flush()

    def clear_session(self, session_id: str) -> None:
        session = self.get_or_create_session(session_id)
        self.db.execute(delete(ChatMessage).where(ChatMessage.session_id == session_id))
        session.summary = ""
        session.summarized_until_message_id = None
        self.db.flush()
