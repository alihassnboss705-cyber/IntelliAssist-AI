import sqlite3
import json
import uuid
from datetime import datetime, timezone

DB_NAME = "chatbot.db"


def get_connection():
    conn = sqlite3.connect(DB_NAME)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_db():
    with get_connection() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS conversations (
                id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                summary TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
        """)

        conn.execute("""
            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                conversation_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                attachments_json TEXT,
                position INTEGER NOT NULL,
                FOREIGN KEY (conversation_id)
                    REFERENCES conversations(id)
                    ON DELETE CASCADE
            )
        """)

        conn.execute("""
            CREATE TABLE IF NOT EXISTS uploaded_files (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                filename TEXT NOT NULL,
                fingerprint TEXT NOT NULL UNIQUE,
                uploaded_at TEXT NOT NULL
            )
        """)

        conn.execute("""
            CREATE TABLE IF NOT EXISTS document_cache (
                fingerprint TEXT PRIMARY KEY,
                filename TEXT NOT NULL,
                chunks_json TEXT NOT NULL,
                embeddings_json TEXT NOT NULL,
                cached_at TEXT NOT NULL
            )
        """)

        conn.execute("""
            CREATE TABLE IF NOT EXISTS todos (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                conversation_id TEXT NOT NULL,
                task_id INTEGER NOT NULL,
                task TEXT NOT NULL,
                status TEXT NOT NULL,
                due_date TEXT,
                position INTEGER NOT NULL,
                FOREIGN KEY (conversation_id)
                    REFERENCES conversations(id)
                    ON DELETE CASCADE,
                UNIQUE (conversation_id, task_id)
            )
        """)

        conn.execute("""
            CREATE TABLE IF NOT EXISTS reminders (
                id TEXT PRIMARY KEY,
                conversation_id TEXT NOT NULL,
                message TEXT NOT NULL,
                due_at TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'pending',
                created_at TEXT NOT NULL,
                delivered_at TEXT,
                FOREIGN KEY (conversation_id)
                    REFERENCES conversations(id)
                    ON DELETE CASCADE
            )
        """)

        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_reminders_due
            ON reminders(status, due_at)
        """)



def file_hash_exists(fingerprint):
    with get_connection() as conn:
        row = conn.execute(
            "SELECT filename FROM uploaded_files WHERE fingerprint = ?",
            (fingerprint,)
        ).fetchone()
        return row["filename"] if row else None


def save_file_hash(filename, fingerprint):
    now = datetime.now(timezone.utc).isoformat()

    with get_connection() as conn:
        conn.execute("""
            INSERT OR IGNORE INTO uploaded_files
                (filename, fingerprint, uploaded_at)
            VALUES (?, ?, ?)
        """, (filename, fingerprint, now))


def save_conversation(conversation_id, title, messages, summary=None):
    now = datetime.now(timezone.utc).isoformat()

    with get_connection() as conn:
        conn.execute("""
            INSERT INTO conversations
                (id, title, summary, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                title = excluded.title,
                summary = excluded.summary,
                updated_at = excluded.updated_at
        """, (conversation_id, title, summary, now, now))

        conn.execute(
            "DELETE FROM messages WHERE conversation_id = ?",
            (conversation_id,)
        )

        for position, message in enumerate(messages):
            conn.execute("""
                INSERT INTO messages
                    (conversation_id, role, content,
                     attachments_json, position)
                VALUES (?, ?, ?, ?, ?)
            """, (
                conversation_id,
                message.get("role", ""),
                message.get("content", ""),
                json.dumps(message.get("attachments", [])),
                position
            ))


def load_conversations():
    with get_connection() as conn:
        conversations = conn.execute("""
            SELECT * FROM conversations
            ORDER BY updated_at DESC
        """).fetchall()

        result = []

        for conversation in conversations:
            rows = conn.execute("""
                SELECT * FROM messages
                WHERE conversation_id = ?
                ORDER BY position ASC
            """, (conversation["id"],)).fetchall()

            messages = []

            for row in rows:
                messages.append({
                    "role": row["role"],
                    "content": row["content"],
                    "attachments": json.loads(
                        row["attachments_json"] or "[]"
                    )
                })

            result.append({
                "id": conversation["id"],
                "title": conversation["title"],
                "summary": conversation["summary"],
                "messages": messages
            })

        return result


def delete_conversation(conversation_id):
    with get_connection() as conn:
        conn.execute(
            "DELETE FROM conversations WHERE id = ?",
            (conversation_id,)
        )



def save_todos(conversation_id, todos):
    """Save Todo List for a conversation."""
    with get_connection() as conn:
        conn.execute(
            "DELETE FROM todos WHERE conversation_id = ?",
            (conversation_id,)
        )

        for position, item in enumerate(todos):
            conn.execute("""
                INSERT INTO todos
                    (conversation_id, task_id, task, status, due_date, position)
                VALUES (?, ?, ?, ?, ?, ?)
            """, (
                conversation_id,
                item.get("id", position + 1),
                item.get("task", ""),
                item.get("status", "pending"),
                item.get("due_date"),
                position
            ))


def load_todos(conversation_id):
    """Load Todo List for a conversation."""
    with get_connection() as conn:
        rows = conn.execute("""
            SELECT task_id, task, status, due_date
            FROM todos
            WHERE conversation_id = ?
            ORDER BY position ASC
        """, (conversation_id,)).fetchall()

        return [
            {
                "id": row["task_id"],
                "task": row["task"],
                "status": row["status"],
                "due_date": row["due_date"]
            }
            for row in rows
        ]


def create_reminder(conversation_id, message, due_at):
    """Create a persistent reminder for a conversation."""
    reminder_id = str(uuid.uuid4())
    created_at = datetime.now(timezone.utc).isoformat()

    with get_connection() as conn:
        conn.execute("""
            INSERT INTO reminders
                (id, conversation_id, message, due_at, status, created_at)
            VALUES (?, ?, ?, ?, 'pending', ?)
        """, (
            reminder_id,
            conversation_id,
            message,
            due_at,
            created_at
        ))

    return reminder_id


def get_due_reminders(now_iso):
    """Return reminders that are due and still pending."""
    with get_connection() as conn:
        rows = conn.execute("""
            SELECT id, conversation_id, message, due_at
            FROM reminders
            WHERE status = 'pending' AND due_at <= ?
            ORDER BY due_at ASC
        """, (now_iso,)).fetchall()

        return [dict(row) for row in rows]


def mark_reminder_delivered(reminder_id, delivered_at):
    """Mark a reminder as delivered."""
    with get_connection() as conn:
        conn.execute("""
            UPDATE reminders
            SET status = 'delivered', delivered_at = ?
            WHERE id = ? AND status = 'pending'
        """, (delivered_at, reminder_id))


def load_reminders(conversation_id):
    """Load reminders belonging to one conversation."""
    with get_connection() as conn:
        rows = conn.execute("""
            SELECT id, message, due_at, status, created_at, delivered_at
            FROM reminders
            WHERE conversation_id = ?
            ORDER BY due_at ASC
        """, (conversation_id,)).fetchall()

        return [dict(row) for row in rows]


init_db()

def save_document_cache(filename, fingerprint, chunks, embeddings):
    """Persist document chunks and their embeddings in SQLite."""
    now = datetime.now(timezone.utc).isoformat()

    with get_connection() as conn:
        conn.execute("""
            INSERT OR REPLACE INTO document_cache
                (fingerprint, filename, chunks_json, embeddings_json, cached_at)
            VALUES (?, ?, ?, ?, ?)
        """, (
            fingerprint,
            filename,
            json.dumps(chunks),
            json.dumps(embeddings),
            now
        ))


def load_document_cache(fingerprint):
    """Load cached chunks and embeddings using the document fingerprint."""
    with get_connection() as conn:
        row = conn.execute("""
            SELECT filename, chunks_json, embeddings_json
            FROM document_cache
            WHERE fingerprint = ?
        """, (fingerprint,)).fetchone()

    if row is None:
        return None

    return {
        "filename": row["filename"],
        "chunks": json.loads(row["chunks_json"]),
        "embeddings": json.loads(row["embeddings_json"])
    }
