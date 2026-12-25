"""Fake data for the three design directions. Nothing here connects to a server or a model."""

SERVERS = [
    {"name": "library", "via": "stdio", "target": "python example_server.py", "status": "ready", "tools": 6},
    {"name": "docs", "via": "http", "target": "https://docs.example.com/mcp", "status": "ready", "tools": 2},
    {"name": "tickets", "via": "http", "target": "https://tickets.example.com/mcp", "status": "sign_in", "tools": 0},
]
MODELS = ["Scripted demo", "Ollama / your-model", "OpenAI / your-model", "Anthropic / your-model", "Google / your-model"]
POLICIES = ["Ask unless read only", "Always ask", "Never ask"]

# name, title, description, kind, server
TOOLS = [
    ("search_books", "Search books", "Search the catalogue by title, author or subject.", "read", "library"),
    ("list_loans", "List loans", "List the open loans of one member.", "read", "library"),
    ("renew_loan", "Renew loan", "Extend the due date of a loan.", "write", "library"),
    ("cancel_hold", "Cancel hold", "Remove a hold. This cannot be undone.", "destroy", "library"),
    ("cover_image", "Cover image", "Return the cover of a book as an image.", "read", "library"),
    ("yearly_report", "Yearly report", "Build a report. Slow, and sends progress.", "read", "library"),
    ("search_docs", "Search docs", "Find pages that match a question.", "read", "docs"),
    ("fetch_page", "Fetch page", "Return one page as Markdown.", "read", "docs"),
]
KIND = {"read": "Read only", "write": "Changes data", "destroy": "Destructive"}
RESOURCES = [
    ("library://rules", "Loan rules", "Plain text"),
    ("library://opening-hours", "Opening hours", "JSON"),
    ("library://books/{isbn}", "One book", "Template, needs isbn"),
]
PROMPTS = [
    ("recommend_a_book", "Recommend a book", "Needs subject"),
    ("overdue_letter", "Overdue letter", "Needs loan_id"),
]

BOOKS = [
    {"title": "Invisible Cities", "author": "Italo Calvino", "isbn": "9780156453806", "on_shelf": False},
    {"title": "Perdido Street Station", "author": "China Miéville", "isbn": "9780345459404", "on_shelf": True},
    {"title": "The City & The City", "author": "China Miéville", "isbn": "9780345497529", "on_shelf": True},
]
LOANS = [
    {"loan_id": 881, "title": "The Left Hand of Darkness", "due": "2027-01-06", "holds": 0},
    {"loan_id": 884, "title": "Invisible Cities", "due": "2027-01-07", "holds": 3},
]
SUBJECTS = ["fiction", "science", "history", "travel"]


def calls() -> dict[str, dict]:
    """All tool calls by id. `start` is seconds since the turn began."""
    return {
        "c1": {
            "tool": "search_books", "server": "library", "caller": "model", "status": "done", "start": 0.8, "ms": 380,
            "args": {"query": "Invisible Cities", "limit": 3}, "result": {"books": BOOKS}, "why": "Read only, so it ran without asking",
        },
        "c2": {
            "tool": "list_loans", "server": "library", "caller": "model", "status": "done", "start": 0.9, "ms": 420,
            "args": {"member_id": 1042, "due_within_days": 7}, "result": {"loans": LOANS},
            "why": "Read only, so it ran without asking",
        },
        "c3": {
            "tool": "renew_loan", "server": "library", "caller": "model", "status": "waiting", "start": 2.2, "ms": None,
            "args": {"loan_id": 881, "weeks": 3}, "result": None, "why": "Changes data, so it needs your answer",
        },
        "m1": {
            "tool": "search_books", "server": "library", "caller": "you", "status": "done", "start": 0, "ms": 380,
            "args": {"query": "cities", "subject": "fiction", "limit": 5}, "result": {"books": BOOKS}, "why": "You ran it from Tools",
        },
    }


RENEWED = {"loan_id": 881, "due": "2027-01-27", "renewals_left": 1}
TURNS = [
    {
        "ask": "Is Invisible Cities on the shelf?", "calls": ["c1"], "secs": 2.0,
        "say": "No, it is on loan right now. **Perdido Street Station** and **The City & The City** are on the shelf.",
    },
    {
        "ask": "Which of my loans are due this week? Renew the ones nobody is waiting for. I am member 1042.",
        "calls": ["c2", "c3"], "secs": 3.1,
        "say": "Two loans are due this week. Three people are waiting for **Invisible Cities**, so that one has to go back. "
        "I can renew **The Left Hand of Darkness** for three weeks.",
    },
]
AFTER = {
    "done": "Done. **The Left Hand of Darkness** is now due on 27 January.",
    "declined": "I did not renew it. **The Left Hand of Darkness** is still due on 6 January.",
}
NEW_COMMAND = {"name": "notes", "command": "uvx", "args": "notes-server --folder ./notes", "env": "NOTES_TOKEN"}
