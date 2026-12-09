import pytest
import database


@pytest.fixture
def test_db(tmp_path, monkeypatch):
    """Use a separate temporary database for every test."""
    test_database = tmp_path / "test_chatbot.db"
    monkeypatch.setattr(database, "DB_NAME", str(test_database))
    database.init_db()
    return test_database


def create_test_conversation(conversation_id="test-conversation"):
    database.save_conversation(
        conversation_id,
        "Test Conversation",
        [{"role": "user", "content": "Hello"}]
    )
    return conversation_id


def test_conversation_save_and_load(test_db):
    create_test_conversation()

    conversations = database.load_conversations()

    assert len(conversations) == 1
    assert conversations[0]["title"] == "Test Conversation"
    assert conversations[0]["messages"][0]["content"] == "Hello"


def test_todo_save_and_load(test_db):
    conversation_id = create_test_conversation()

    todos = [
        {
            "id": 1,
            "task": "Complete AI Chatbot",
            "status": "pending",
            "due_date": "2026-12-01"
        }
    ]

    database.save_todos(conversation_id, todos)
    loaded_todos = database.load_todos(conversation_id)

    assert len(loaded_todos) == 1
    assert loaded_todos[0]["task"] == "Complete AI Chatbot"
    assert loaded_todos[0]["status"] == "pending"


def test_reminder_create_and_load(test_db):
    conversation_id = create_test_conversation()

    reminder_id = database.create_reminder(
        conversation_id,
        "Test chatbot",
        "2026-12-01T10:00:00+00:00"
    )

    reminders = database.load_reminders(conversation_id)

    assert len(reminders) == 1
    assert reminders[0]["id"] == reminder_id
    assert reminders[0]["message"] == "Test chatbot"
    assert reminders[0]["status"] == "pending"


def test_due_reminder_detection(test_db):
    conversation_id = create_test_conversation()

    database.create_reminder(
        conversation_id,
        "Due reminder",
        "2026-11-30T10:00:00+00:00"
    )

    database.create_reminder(
        conversation_id,
        "Future reminder",
        "2026-12-30T10:00:00+00:00"
    )

    due_reminders = database.get_due_reminders(
        "2026-11-30T11:00:00+00:00"
    )

    assert len(due_reminders) == 1
    assert due_reminders[0]["message"] == "Due reminder"


def test_reminder_delivery_status(test_db):
    conversation_id = create_test_conversation()

    reminder_id = database.create_reminder(
        conversation_id,
        "Delivery test",
        "2026-11-30T10:00:00+00:00"
    )

    delivered_at = "2026-11-30T11:00:00+00:00"

    database.mark_reminder_delivered(reminder_id, delivered_at)

    reminders = database.load_reminders(conversation_id)

    assert reminders[0]["status"] == "delivered"
    assert reminders[0]["delivered_at"] == delivered_at


def test_delete_conversation(test_db):
    conversation_id = create_test_conversation()

    database.create_reminder(
        conversation_id,
        "Delete test",
        "2026-12-01T10:00:00+00:00"
    )

    database.delete_conversation(conversation_id)

    assert database.load_conversations() == []
    assert database.load_reminders(conversation_id) == []
