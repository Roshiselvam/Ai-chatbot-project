from datetime import datetime, timezone

from flask_login import UserMixin

from extensions import db


def utcnow():
    """Naive UTC timestamp (datetime.utcnow() is deprecated since Python 3.12)."""
    return datetime.now(timezone.utc).replace(tzinfo=None)


class User(db.Model, UserMixin):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(80), nullable=False)               # not unique
    email = db.Column(db.String(120), unique=True, nullable=False, index=True)
    password = db.Column(db.String(255), nullable=False)              # hashes can exceed 200 chars

    sessions = db.relationship("ChatSession", backref="user", lazy=True,
                               cascade="all, delete-orphan")
    messages = db.relationship("ChatHistory", backref="user", lazy=True,
                               cascade="all, delete-orphan")


class ChatSession(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("user.id"), nullable=False, index=True)
    title = db.Column(db.String(200), nullable=False, default="New Chat")
    created_at = db.Column(db.DateTime, default=utcnow)
    updated_at = db.Column(db.DateTime, default=utcnow, onupdate=utcnow)

    messages = db.relationship("ChatHistory", backref="session", lazy=True,
                               cascade="all, delete-orphan")


class ChatHistory(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("user.id"), nullable=False, index=True)
    session_id = db.Column(db.Integer, db.ForeignKey("chat_session.id"), nullable=False, index=True)
    role = db.Column(db.String(10), nullable=False)                   # "user" | "bot"
    content = db.Column(db.Text, nullable=False)
    timestamp = db.Column(db.DateTime, default=utcnow, index=True)
