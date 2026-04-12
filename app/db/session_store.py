"""
Session Store — CRUD for chat sessions and messages.
"""

import uuid
from datetime import datetime

from sqlalchemy.orm import Session as DBSession

from .models import Message, Session


def create_session(db: DBSession, repo_id: str, first_message: str) -> Session:
    """Create a new chat session, auto-named from first message."""
    name = first_message[:50].strip()
    if len(first_message) > 50:
        name += "..."

    session = Session(
        id=uuid.uuid4(),
        repo_id=repo_id,
        name=name,
    )
    db.add(session)
    db.commit()
    db.refresh(session)
    return session


def list_sessions(db: DBSession, repo_id: str) -> list[Session]:
    """List all sessions for a repo, newest first."""
    return (
        db.query(Session)
        .filter(Session.repo_id == repo_id)
        .order_by(Session.updated_at.desc())
        .all()
    )


def get_session(db: DBSession, session_id: uuid.UUID) -> Session | None:
    """Get a session by ID."""
    return db.query(Session).filter(Session.id == session_id).first()


def delete_session(db: DBSession, session_id: uuid.UUID) -> bool:
    """Delete a session and its messages."""
    session = get_session(db, session_id)
    if not session:
        return False
    db.delete(session)
    db.commit()
    return True


def add_message(
    db: DBSession,
    session_id: uuid.UUID,
    role: str,
    content: str,
    tool_calls: list[dict] | None = None,
) -> Message:
    """Add a message to a session."""
    message = Message(
        id=uuid.uuid4(),
        session_id=session_id,
        role=role,
        content=content,
        tool_calls=tool_calls,
    )
    db.add(message)

    # Update session's updated_at
    session = get_session(db, session_id)
    if session:
        session.updated_at = datetime.utcnow()

    db.commit()
    db.refresh(message)
    return message


def get_messages(db: DBSession, session_id: uuid.UUID) -> list[Message]:
    """Get all messages for a session, oldest first."""
    return (
        db.query(Message)
        .filter(Message.session_id == session_id)
        .order_by(Message.created_at.asc())
        .all()
    )
