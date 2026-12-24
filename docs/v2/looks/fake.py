"""Fake data shared by the three looks. Nothing here connects to a server or a model."""

import streamlit as st


def tighten(top: str) -> None:
    """The only custom CSS in the looks: less empty space above and below the page."""
    st.html(
        f"<style>[data-testid=stMainBlockContainer]{{padding:{top} 3rem 1rem}}"
        "[data-testid=stSidebarHeader]{height:1.5rem;min-height:0;padding:0;margin:0}</style>"
    )


def show_result(result: dict) -> None:
    """A list of rows becomes a table, anything else stays JSON."""
    rows = next((v for v in result.values() if isinstance(v, list)), None)
    if rows:
        st.dataframe(rows, hide_index=True)
    else:
        st.json(result)


SERVERS = [
    {"name": "library", "transport": "stdio", "target": "python example_server.py", "state": "Connected", "tools": 6},
    {"name": "docs", "transport": "HTTP", "target": "https://docs.example.com/mcp", "state": "Connected", "tools": 2},
    {"name": "tickets", "transport": "HTTP", "target": "https://tickets.example.com/mcp", "state": "Sign in", "tools": 0},
]
STATE_COLOR = {"Connected": "green", "Sign in": "orange"}

MODELS = ["Ollama / your-model", "OpenAI / your-model", "Anthropic / your-model", "Google / your-model"]

TOOLS = [
    {"name": "search_books", "about": "Search the catalogue by title, author or subject.", "kind": "Read only"},
    {"name": "list_loans", "about": "List the open loans of one member.", "kind": "Read only"},
    {"name": "renew_loan", "about": "Extend the due date of a loan.", "kind": "Changes data"},
    {"name": "cancel_hold", "about": "Remove a hold. This cannot be undone.", "kind": "Destructive"},
    {"name": "cover_image", "about": "Return the cover of a book as an image.", "kind": "Read only"},
    {"name": "yearly_report", "about": "Build a report. Slow, and sends progress.", "kind": "Read only"},
]
KIND_COLOR = {"Read only": "gray", "Changes data": "orange", "Destructive": "red"}
RESOURCES = {
    "library://rules": "Loan rules. Plain text.",
    "library://opening-hours": "Opening hours. JSON.",
    "library://books/{isbn}": "One book. Template with one parameter.",
}
PROMPTS = {
    "recommend_a_book": "Ask for a suggestion. One argument: subject.",
    "overdue_letter": "Write a reminder. One argument: loan_id.",
}

QUESTION = "Which of my loans are due this week? Renew the ones nobody is waiting for. I am member 1042."
LOANS = [
    {"loan_id": 881, "title": "The Left Hand of Darkness", "due": "2027-01-06", "holds": 0},
    {"loan_id": 884, "title": "Invisible Cities", "due": "2027-01-07", "holds": 3},
]
CALLS = [
    {
        "name": "list_loans", "server": "library", "ms": 42, "args": {"member_id": 1042, "due_within_days": 7},
        "result": {"loans": LOANS}, "note": "Ran without asking: read only",
    },
    {
        "name": "renew_loan", "server": "library", "ms": 65, "args": {"loan_id": 881, "weeks": 3},
        "result": {"loan_id": 881, "due": "2027-01-27", "renewals_left": 1}, "note": "You allowed this call",
    },
]
ANSWER = (
    "Two loans are due this week. I renewed **The Left Hand of Darkness**, now due 27 January. "
    "**Invisible Cities** has three people waiting, so it still has to go back by 7 January."
)

SUBJECTS = ["fiction", "science", "history", "travel"]
SEARCH_ARGS = {"query": "cities", "subject": "fiction", "limit": 5}
BOOKS = [
    {"isbn": "9780156453806", "title": "Invisible Cities", "author": "Italo Calvino", "available": False},
    {"isbn": "9780345459404", "title": "Perdido Street Station", "author": "China Miéville", "available": True},
    {"isbn": "9780345497529", "title": "The City & The City", "author": "China Miéville", "available": True},
]
SEARCH_SCHEMA = {
    "type": "object",
    "properties": {
        "query": {"type": "string", "description": "Words to look for"},
        "subject": {"type": "string", "enum": SUBJECTS},
        "limit": {"type": "integer", "minimum": 1, "maximum": 50, "default": 10},
        "available_only": {"type": "boolean"},
    },
    "required": ["query"],
}
