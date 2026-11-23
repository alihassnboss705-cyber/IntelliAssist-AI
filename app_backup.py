import streamlit as st
import os
import sys
import json
import shlex
import signal
import uuid
import time
import tempfile
import subprocess
from pathlib import Path
from dotenv import load_dotenv
from google import genai
from google.genai import types
from utils.token_counter import count_conversation_tokens


# ==========================================
# 1. CONFIGURATION
# ==========================================

MODEL_NAME = "gemini-3.5-flash-lite"
MAX_ITERATIONS = 10
TOOL_VERSION = 4

SYSTEM_PROMPT = """
You are a helpful AI assistant.

Rules:
1. Answer in simple language.
2. Explain technical concepts with examples.
3. Keep answers clear and useful.
4. Remember the conversation context.
5. Use todo_write for complex multi-step work.
6. When the user explicitly asks to create, update, or manage a Todo List,
   you MUST call todo_write.
7. Provide the complete updated task list whenever calling todo_write.
8. Update task statuses as work progresses.
9. Follow the latest valid harness reminders.
10. Treat system-reminder blocks as additional harness guidance.
11. Use run_command only for approved commands.
12. Use task_output to check a background task's status and output.
13. Use task_stop only when asked to stop a running task.
14. A task starting successfully does not mean it has completed.
15. Never claim a background task succeeded until task_output confirms it.
"""


# ==========================================
# 2. LOAD API KEY
# ==========================================

load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")


# ==========================================
# 3. STREAMLIT UI
# ==========================================

st.set_page_config(
    page_title="Gemini AI Chatbot",
    page_icon="🤖",
    layout="centered"
)

st.title("Gemini AI Chatbot")
st.write("Welcome! Ask me anything.")


# ==========================================
# 4. SESSION STATE INITIALIZATION
# ==========================================

DEFAULT_STATE = {
    "messages": [],
    "token_count": None,
    "client": None,
    "chat": None,
    "chat_tool_version": None,
    "pending_reminders": [],
    "todos": [],
    "tool_logs": [],
    "task_registry": {}
}

for key, default_value in DEFAULT_STATE.items():
    if key not in st.session_state:
        if isinstance(default_value, (list, dict)):
            st.session_state[key] = default_value.copy()
        else:
            st.session_state[key] = default_value


# ==========================================
# 5. REMINDER QUEUE
# ==========================================

def enqueue_reminder(message):
    if not isinstance(message, str):
        return False

    message = message.strip()

    if not message:
        return False

    if message not in st.session_state.pending_reminders:
        st.session_state.pending_reminders.append(message)
        return True

    return False


def drain_reminders():
    reminders = st.session_state.pending_reminders.copy()
    st.session_state.pending_reminders.clear()
    return reminders


# ==========================================
# 6. SYSTEM REMINDER INJECTION
# ==========================================

def inject_reminders(user_message):
    reminders = drain_reminders()

    if not reminders:
        return user_message

    reminder_text = "\n".join(
        f"- {reminder}" for reminder in reminders
    )

    reminder_block = f"""
<system-reminder>
The following information comes from the harness,
not directly from the user.

{reminder_text}
</system-reminder>
"""

    return user_message + "\n\n" + reminder_block


def attach_reminders_to_parts(parts):
    reminders = drain_reminders()

    if not reminders:
        return parts

    reminder_text = "\n".join(
        f"- {reminder}" for reminder in reminders
    )

    reminder_block = f"""
<system-reminder>
New harness information:

{reminder_text}
</system-reminder>
"""

    parts.append(types.Part.from_text(text=reminder_block))
    return parts


# ==========================================
# 7. CALCULATOR TOOL
# ==========================================

def calculator(a, b):
    """Multiply two numbers."""
    return a * b


calculator_declaration = types.FunctionDeclaration(
    name="calculator",
    description="Multiply two numbers and return the result.",
    parameters_json_schema={
        "type": "object",
        "properties": {
            "a": {"type": "number", "description": "First number"},
            "b": {"type": "number", "description": "Second number"}
        },
        "required": ["a", "b"]
    }
)

calculator_tool = types.Tool(
    function_declarations=[calculator_declaration]
)


# ==========================================
# 8. TODO WRITE TOOL
# ==========================================

def todo_write(tasks):
    if not isinstance(tasks, list):
        return {"error": "Tasks must be provided as a list."}

    updated_tasks = []
    allowed_statuses = {"pending", "in_progress", "completed"}

    for index, task in enumerate(tasks):
        if not isinstance(task, dict):
            continue

        task_name = str(task.get("task", "")).strip()
        status = str(task.get("status", "pending")).lower().strip()

        if not task_name:
            continue

        if status not in allowed_statuses:
            status = "pending"

        updated_tasks.append({
            "id": index + 1,
            "task": task_name,
            "status": status
        })

    st.session_state.todos = updated_tasks

    todo_summary = "\n".join(
        f"{item['id']}. {item['task']} - {item['status']}"
        for item in updated_tasks
    )

    if updated_tasks:
        enqueue_reminder(
            "Updated task list. Follow this plan:\n" + todo_summary
        )

    return {
        "status": "Todo list updated successfully",
        "total_tasks": len(updated_tasks),
        "todos": updated_tasks
    }


todo_declaration = types.FunctionDeclaration(
    name="todo_write",
    description=(
        "Create or update the agent's task list. "
        "MUST be called when the user explicitly asks "
        "to create, update, or manage a Todo List. "
        "Provide the complete updated task list each time."
    ),
    parameters_json_schema={
        "type": "object",
        "properties": {
            "tasks": {
                "type": "array",
                "description": "Complete updated task list",
                "items": {
                    "type": "object",
                    "properties": {
                        "task": {"type": "string"},
                        "status": {
                            "type": "string",
                            "enum": ["pending", "in_progress", "completed"]
                        }
                    },
                    "required": ["task", "status"]
                }
            }
        },
        "required": ["tasks"]
    }
)

todo_tool = types.Tool(
    function_declarations=[todo_declaration]
)


# ==========================================
# 9. PROJECT AND SUBAGENT CONFIGURATION
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parent

SUBAGENT_SYSTEM_PROMPT = """
You are a read-only project exploration subagent.

Your job is to explore the project and answer the given task.

Rules:
1. Use list_project_files to find files.
2. Use read_project_file to inspect code.
3. Never modify or delete files.
4. Do not read .env or secret files.
5. Provide file paths and function names.
6. Include line numbers when possible.
7. Return a concise final report.
"""


# ==========================================
# 10. SUBAGENT TOOL FUNCTIONS
# ==========================================

def list_project_files(directory="."):
    try:
        target = (PROJECT_ROOT / directory).resolve()

        if not target.is_relative_to(PROJECT_ROOT):
            return {"error": "Access denied"}

        if not target.is_dir():
            return {"error": "Directory not found"}

        ignored = {
            ".git", "venv", ".venv", "__pycache__", "node_modules"
        }

        project_files = []

        for root, dirs, filenames in os.walk(target):
            dirs[:] = [
                name for name in dirs
                if name not in ignored and not name.startswith(".")
            ]

            for filename in filenames:
                if filename == ".env":
                    continue

                full_path = Path(root) / filename
                project_files.append(
                    str(full_path.relative_to(PROJECT_ROOT))
                )

                if len(project_files) >= 100:
                    return project_files

        return project_files

    except Exception as e:
        return {"error": str(e)}


def read_project_file(file_path):
    try:
        target = (PROJECT_ROOT / file_path).resolve()

        if not target.is_relative_to(PROJECT_ROOT):
            return {"error": "Access denied"}

        if not target.is_file():
            return {"error": "File not found"}

        if target.name == ".env":
            return {"error": "Access denied"}

        content = target.read_text(encoding="utf-8")
        content = content[:20000]

        return {
            "file": str(target.relative_to(PROJECT_ROOT)),
            "content": content
        }

    except Exception as e:
        return {"error": str(e)}


# ==========================================
# 11. SUBAGENT TOOL DECLARATIONS
# ==========================================

list_files_declaration = types.FunctionDeclaration(
    name="list_project_files",
    description="List files inside the project directory.",
    parameters_json_schema={
        "type": "object",
        "properties": {
            "directory": {
                "type": "string",
                "description": "Directory path, default is ."
            }
        }
    }
)

read_file_declaration = types.FunctionDeclaration(
    name="read_project_file",
    description="Read a project source file without modifying it.",
    parameters_json_schema={
        "type": "object",
        "properties": {
            "file_path": {
                "type": "string",
                "description": "Relative path of the file"
            }
        },
        "required": ["file_path"]
    }
)

SUBAGENT_TOOL = types.Tool(
    function_declarations=[
        list_files_declaration,
        read_file_declaration
    ]
)


# ==========================================
# 12. BACKGROUND TASK SYSTEM
# ==========================================

def validate_command(command):
    """
    Only allow a small set of known commands.
    No shell=True, pipes, redirects, or command chaining.
    """
    if not isinstance(command, str) or not command.strip():
        return None, "Command must be a non-empty string."

    try:
        parts = shlex.split(command)
    except ValueError as e:
        return None, f"Invalid command format: {e}"

    if not parts:
        return None, "Command is empty."

    blocked_tokens = {";", "&&", "||", "|", ">", ">>", "<", "<<", "&"}

    if any(token in blocked_tokens for token in parts):
        return None, "Shell operators are not allowed."

    # Short demo command: sleep 1 to sleep 300 seconds.
    if parts[0] == "sleep":
        if len(parts) != 2:
            return None, "Use sleep with one number, e.g. sleep 10."

        try:
            seconds = int(parts[1])
        except ValueError:
            return None, "Sleep duration must be a whole number."

        if not 1 <= seconds <= 300:
            return None, "Sleep duration must be between 1 and 300 seconds."

        executable = shutil_which("sleep")
        if not executable:
            return None, "sleep command was not found."

        return [executable, str(seconds)], None

    # Only allow these exact Python module commands.
    if parts == ["python", "-m", "pytest"] or parts == ["python3", "-m", "pytest"]:
        return [sys.executable, "-m", "pytest"], None

    if parts == ["python", "-m", "compileall", "."] or parts == ["python3", "-m", "compileall", "."]:
        return [sys.executable, "-m", "compileall", "."], None

    # Fixed npm commands.
    if parts in (
        ["npm", "test"],
        ["npm", "run", "build"],
        ["npm", "run", "lint"]
    ):
        executable = shutil_which("npm")
        if not executable:
            return None, "npm was not found on this system."
        return [executable] + parts[1:], None

    # Fixed git inspection commands.
    if parts in (
        ["git", "status"],
        ["git", "diff", "--stat"]
    ):
        executable = shutil_which("git")
        if not executable:
            return None, "git was not found on this system."
        return [executable] + parts[1:], None

    return None, (
        "Command not allowed. Approved commands: sleep 10, "
        "python -m pytest, python -m compileall ., npm test, "
        "npm run build, npm run lint, git status, git diff --stat."
    )


def shutil_which(command_name):
    """Find an installed executable without importing extra shell tools."""
    from shutil import which
    return which(command_name)


def refresh_task_status(task):
    process = task.get("process")

    if process is None:
        return task.get("status", "unknown")

    return_code = process.poll()

    if return_code is None:
        task["status"] = "running"
    else:
        task["exit_code"] = return_code
        task["status"] = "completed" if return_code == 0 else "failed"
        task["finished_at"] = time.time()

    return task["status"]


def read_task_log(task, max_chars=10000):
    log_path = task.get("log_path")

    if not log_path or not os.path.exists(log_path):
        return ""

    try:
        with open(log_path, "rb") as log_file:
            log_file.seek(0, os.SEEK_END)
            file_size = log_file.tell()
            log_file.seek(max(0, file_size - max_chars * 4))
            raw_output = log_file.read()

        return raw_output.decode("utf-8", errors="replace")[-max_chars:]

    except Exception as e:
        return f"Could not read task output: {e}"


def run_command(command):
    """Start an approved command as a background process."""
    command_args, error = validate_command(command)

    if error:
        return {"error": error}

    task_id = str(uuid.uuid4())[:8]
    log_fd, log_path = tempfile.mkstemp(
        prefix=f"chatbot_task_{task_id}_",
        suffix=".log"
    )
    os.close(log_fd)

    try:
        with open(log_path, "wb") as log_file:
            process = subprocess.Popen(
                command_args,
                cwd=str(PROJECT_ROOT),
                stdin=subprocess.DEVNULL,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                shell=False,
                start_new_session=True
            )

        task = {
            "task_id": task_id,
            "command": command,
            "process": process,
            "log_path": log_path,
            "status": "running",
            "exit_code": None,
            "started_at": time.time(),
            "finished_at": None
        }

        st.session_state.task_registry[task_id] = task

        return {
            "message": "Background task started.",
            "task_id": task_id,
            "command": command,
            "status": "running"
        }

    except Exception as e:
        try:
            os.remove(log_path)
        except OSError:
            pass
        return {"error": f"Could not start task: {e}"}


def task_output(task_id):
    """Check a task's current status and output."""
    task_id = str(task_id).strip()
    task = st.session_state.task_registry.get(task_id)

    if not task:
        return {"error": f"Task ID not found: {task_id}"}

    status = refresh_task_status(task)
    output = read_task_log(task)

    return {
        "task_id": task_id,
        "command": task["command"],
        "status": status,
        "exit_code": task.get("exit_code"),
        "output": output or "(No output yet.)"
    }


def task_stop(task_id):
    """Stop a running background task."""
    task_id = str(task_id).strip()
    task = st.session_state.task_registry.get(task_id)

    if not task:
        return {"error": f"Task ID not found: {task_id}"}

    process = task.get("process")
    status = refresh_task_status(task)

    if process is None or status != "running":
        return {
            "task_id": task_id,
            "status": status,
            "message": "Task is not running."
        }

    try:
        os.killpg(process.pid, signal.SIGTERM)

        try:
            process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait(timeout=3)

        refresh_task_status(task)

        if task["status"] == "completed":
            task["status"] = "stopped"

        return {
            "task_id": task_id,
            "status": task["status"],
            "message": "Stop signal sent to task."
        }

    except ProcessLookupError:
        refresh_task_status(task)
        return {
            "task_id": task_id,
            "status": task["status"],
            "message": "Task process had already stopped."
        }

    except Exception as e:
        return {"error": f"Could not stop task: {e}"}


# ==========================================
# 13. BACKGROUND TASK TOOL DECLARATIONS
# ==========================================

run_command_declaration = types.FunctionDeclaration(
    name="run_command",
    description=(
        "Start an approved command in the background. "
        "Returns a task ID immediately. Approved commands include "
        "sleep 10, python -m pytest, python -m compileall ., "
        "npm test, npm run build, npm run lint, git status, "
        "and git diff --stat."
    ),
    parameters_json_schema={
        "type": "object",
        "properties": {
            "command": {
                "type": "string",
                "description": "One approved command to run."
            }
        },
        "required": ["command"]
    }
)

task_output_declaration = types.FunctionDeclaration(
    name="task_output",
    description="Check the status and output of a background task using its task ID.",
    parameters_json_schema={
        "type": "object",
        "properties": {
            "task_id": {
                "type": "string",
                "description": "ID returned by run_command."
            }
        },
        "required": ["task_id"]
    }
)

task_stop_declaration = types.FunctionDeclaration(
    name="task_stop",
    description="Stop a running background task using its task ID.",
    parameters_json_schema={
        "type": "object",
        "properties": {
            "task_id": {
                "type": "string",
                "description": "ID returned by run_command."
            }
        },
        "required": ["task_id"]
    }
)

background_task_tool = types.Tool(
    function_declarations=[
        run_command_declaration,
        task_output_declaration,
        task_stop_declaration
    ]
)


# ==========================================
# 14. MAIN AGENT TOOL DECLARATION
# ==========================================

agent_declaration = types.FunctionDeclaration(
    name="agent",
    description=(
        "Delegate complex project exploration tasks "
        "to a separate subagent with fresh context."
    ),
    parameters_json_schema={
        "type": "object",
        "properties": {
            "task": {
                "type": "string",
                "description": "Complete task for subagent"
            }
        },
        "required": ["task"]
    }
)

agent_tool = types.Tool(
    function_declarations=[agent_declaration]
)


# ==========================================
# 15. SUBAGENT EXECUTION
# ==========================================

def run_subagent(task):
    sub_chat = st.session_state.client.chats.create(
        model=MODEL_NAME,
        config=types.GenerateContentConfig(
            system_instruction=SUBAGENT_SYSTEM_PROMPT,
            tools=[SUBAGENT_TOOL]
        )
    )

    response = sub_chat.send_message(task)

    for _ in range(MAX_ITERATIONS):
        function_calls = response.function_calls or []

        if not function_calls:
            return response.text or "Subagent returned no answer."

        function_response_parts = []

        for function_call in function_calls:
            tool_name = function_call.name
            tool_args = dict(function_call.args or {})

            if tool_name == "list_project_files":
                result = list_project_files(
                    tool_args.get("directory", ".")
                )

            elif tool_name == "read_project_file":
                result = read_project_file(
                    tool_args["file_path"]
                )

            else:
                result = {
                    "error": f"Unknown subagent tool: {tool_name}"
                }

            function_response_parts.append(
                types.Part.from_function_response(
                    name=tool_name,
                    response={"result": result}
                )
            )

        response = sub_chat.send_message(function_response_parts)

    return "Subagent stopped: maximum iterations reached."


# ==========================================
# 16. MAIN TOOL EXECUTION
# ==========================================

def execute_tool(name, args):
    try:
        if name == "calculator":
            return calculator(args["a"], args["b"])

        elif name == "agent":
            return run_subagent(args["task"])

        elif name == "todo_write":
            return todo_write(args["tasks"])

        elif name == "run_command":
            return run_command(args["command"])

        elif name == "task_output":
            return task_output(args["task_id"])

        elif name == "task_stop":
            return task_stop(args["task_id"])

        return {"error": f"Unknown tool: {name}"}

    except Exception as e:
        return {"error": str(e)}


# ==========================================
# 17. INITIALIZE GEMINI CLIENT AND CHAT
# ==========================================

if not api_key:
    st.error("API Key not found! Check your .env file.")
    st.stop()

if st.session_state.client is None:
    st.session_state.client = genai.Client(api_key=api_key)

if (
    st.session_state.chat is None
    or st.session_state.chat_tool_version != TOOL_VERSION
):
    st.session_state.chat = st.session_state.client.chats.create(
        model=MODEL_NAME,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            tools=[
                calculator_tool,
                agent_tool,
                todo_tool,
                background_task_tool
            ]
        )
    )

    st.session_state.chat_tool_version = TOOL_VERSION


# ==========================================
# 18. TOKEN DISPLAY
# ==========================================

if st.session_state.token_count is not None:
    st.metric("Conversation Tokens", st.session_state.token_count)
else:
    st.caption("Conversation Tokens: Not calculated yet")


# ==========================================
# 19. CONVERSATION JSON SIZE
# ==========================================

conversation_json = json.dumps(st.session_state.messages)

st.caption(
    f"Conversation JSON size: {len(conversation_json)} characters"
)


# ==========================================
# 20. TEST REMINDER BUTTON
# ==========================================

if st.button("Test Reminder Queue", use_container_width=True):
    first = enqueue_reminder(
        "Always explain technical concepts with examples."
    )
    second = enqueue_reminder(
        "Do not modify files without permission."
    )

    if first or second:
        st.success("Reminder test completed!")
    else:
        st.info("These reminders are already in the queue.")


# ==========================================
# 21. PENDING REMINDERS DISPLAY
# ==========================================

with st.expander("Pending Reminders Queue", expanded=True):
    if st.session_state.pending_reminders:
        for index, reminder in enumerate(
            st.session_state.pending_reminders,
            start=1
        ):
            st.write(f"{index}. {reminder}")
    else:
        st.caption("No pending reminders.")


# ==========================================
# 22. AGENT TODO LIST DISPLAY
# ==========================================

with st.expander("Agent Todo List", expanded=True):
    if st.session_state.todos:
        for item in st.session_state.todos:
            if item["status"] == "completed":
                icon = "✅"
            elif item["status"] == "in_progress":
                icon = "🔄"
            else:
                icon = "⬜"

            st.write(
                f"{icon} {item['task']} ({item['status']})"
            )
    else:
        st.caption("No tasks created yet.")


# ==========================================
# 23. BACKGROUND TASK DASHBOARD
# ==========================================

with st.expander("Background Tasks", expanded=True):
    if st.session_state.task_registry:
        for task_id, task in list(
            st.session_state.task_registry.items()
        )[::-1][:20]:
            status = refresh_task_status(task)

            st.write(
                f"**Task ID:** `{task_id}`  |  "
                f"**Status:** {status}"
            )
            st.caption(f"Command: {task['command']}")

            if status == "running":
                if st.button(
                    f"Stop {task_id}",
                    key=f"stop_{task_id}"
                ):
                    result = task_stop(task_id)
                    st.write(result)
                    st.rerun()

            with st.expander(f"Output: {task_id}"):
                output = read_task_log(task)
                st.code(output or "No output yet.")

    else:
        st.caption("No background tasks yet.")


# ==========================================
# 24. TOOL EXECUTION LOG
# ==========================================

with st.expander("Tool Execution Logs"):
    if st.session_state.tool_logs:
        for log in st.session_state.tool_logs[-20:]:
            st.write(log)
    else:
        st.caption("No tool calls yet.")


# ==========================================
# 25. DISPLAY OLD MESSAGES
# ==========================================

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])


# ==========================================
# 26. USER INPUT
# ==========================================

user_input = st.chat_input("Type your message...")

if user_input:
    st.session_state.messages.append({
        "role": "user",
        "content": user_input
    })

    with st.chat_message("user"):
        st.write(user_input)

    try:
        # Inject pending reminders.
        outgoing_message = inject_reminders(user_input)

        # Send user message to Gemini.
        response = st.session_state.chat.send_message(
            outgoing_message
        )

        # Main agent tool loop.
        for iteration in range(MAX_ITERATIONS):
            function_calls = response.function_calls or []

            if not function_calls:
                break

            function_response_parts = []

            for function_call in function_calls:
                tool_name = function_call.name
                tool_args = dict(function_call.args or {})

                st.session_state.tool_logs.append(
                    f"Calling: {tool_name} | Args: {tool_args}"
                )

                tool_result = execute_tool(tool_name, tool_args)

                if (
                    isinstance(tool_result, dict)
                    and "error" in tool_result
                ):
                    function_response = {
                        "error": tool_result["error"]
                    }
                else:
                    function_response = {
                        "result": tool_result
                    }

                function_response_parts.append(
                    types.Part.from_function_response(
                        name=tool_name,
                        response=function_response
                    )
                )

            # Attach any new reminders before returning tool results.
            function_response_parts = attach_reminders_to_parts(
                function_response_parts
            )

            response = st.session_state.chat.send_message(
                function_response_parts
            )

        else:
            st.warning("Maximum tool iterations reached.")

        # Final AI response.
        answer = response.text or "No text response received."

        st.session_state.messages.append({
            "role": "assistant",
            "content": answer
        })

        with st.chat_message("assistant"):
            st.write(answer)

        # Count tokens.
        try:
            token_count = count_conversation_tokens(
                st.session_state.client,
                MODEL_NAME,
                st.session_state.chat
            )
            st.session_state.token_count = token_count

        except Exception as token_error:
            st.warning(f"Token counting error: {token_error}")

        st.rerun()

    except Exception as e:
        st.error(f"Error: {e}")

        st.session_state.messages.append({
            "role": "assistant",
            "content": f"Error: {e}"
        })


# ==========================================
# 27. CLEAR CONVERSATION
# ==========================================

if st.button("Clear Conversation", use_container_width=True):
    st.session_state.messages = []
    st.session_state.token_count = None
    st.session_state.chat = None
    st.session_state.chat_tool_version = None
    st.session_state.pending_reminders = []
    st.session_state.todos = []
    st.session_state.tool_logs = []

    # Do not clear the task registry here:
    # background processes may still be running.
    st.rerun()
