"""The library desk: a small server to try the app with. It needs no key and no network.

It keeps its data in memory. Run it over HTTP with: python -m streamlit_mcp_playground.example_server --http
"""

from __future__ import annotations

import argparse
import asyncio
import struct
import zlib
from datetime import date, timedelta
from pathlib import Path
from typing import Annotated, Any, Literal

from fastmcp import Context, FastMCP
from fastmcp.exceptions import ToolError
from fastmcp.skills.provider import SkillsDirectoryProvider
from fastmcp.utilities.tasks import TaskConfig
from fastmcp.utilities.types import Image
from fastmcp_tasks import TasksExtension
from mcp.types import ElicitRequest, ElicitRequestFormParams, InputRequiredResult, ToolAnnotations
from pydantic import BaseModel, Field

server = FastMCP("Library desk", instructions="Search books, see loans, renew loans and cancel holds.")
# One skill: how to work out the fee for a late book. The files are in the folder example_skills.
server.add_provider(SkillsDirectoryProvider(Path(__file__).parent / "example_skills"))
# Tasks for the tool check_shelves. They live in the memory of this process, for at most 15 minutes.
server.add_extension(TasksExtension())
MODERN = "2026-07-28"
READ = ToolAnnotations(read_only_hint=True)
Subject = Literal["fiction", "science", "history", "travel"]


class Book(BaseModel):
    title: str
    author: str
    isbn: str
    on_shelf: bool


class Books(BaseModel):
    books: list[Book]


class Loan(BaseModel):
    loan_id: int
    title: str
    due: date
    holds: int


class Loans(BaseModel):
    loans: list[Loan]


class Renewal(BaseModel):
    loan_id: int
    due: date
    renewals_left: int


class Weeks(BaseModel):
    weeks: int = Field(ge=1, le=4, description="From 1 to 4")


CATALOGUE = [
    ("Invisible Cities", "Italo Calvino", "9780156453806", "fiction", False),
    ("Perdido Street Station", "China Miéville", "9780345459404", "fiction", True),
    ("The City & The City", "China Miéville", "9780345497529", "fiction", True),
    ("The Left Hand of Darkness", "Ursula K. Le Guin", "9780441478125", "fiction", False),
    ("The Selfish Gene", "Richard Dawkins", "9780199291151", "science", True),
    ("The Making of the Atomic Bomb", "Richard Rhodes", "9780671657192", "history", True),
    ("In Patagonia", "Bruce Chatwin", "9780142437193", "travel", True),
]


class Desk:
    """The state of one running server."""

    def __init__(self) -> None:
        today = date.today()
        self.loans = {
            881: [1042, "The Left Hand of Darkness", today + timedelta(days=4), 0, 2],
            884: [1042, "Invisible Cities", today + timedelta(days=5), 3, 1],
            902: [1042, "In Patagonia", today + timedelta(days=16), 0, 2],
        }
        self.holds = {51: "Perdido Street Station", 52: "The Selfish Gene"}


desk = Desk()


@server.tool(title="Search books", annotations=READ)
def search_books(
    query: Annotated[str, Field(description="Words to look for in the title or author")],
    subject: Annotated[Subject | None, Field(description="Leave empty for all subjects")] = None,
    limit: Annotated[int, Field(ge=1, le=50)] = 5,
    on_shelf: Annotated[bool | None, Field(description="Only books that are here, or only books on loan")] = None,
) -> Books:
    """Search the catalogue by title, author or subject."""
    words = query.lower().split()
    found = [
        Book(title=title, author=author, isbn=isbn, on_shelf=here)
        for title, author, isbn, about, here in CATALOGUE
        if any(_stem(word) in f"{title} {author}".lower() for word in words)
        and subject in (None, about)
        and on_shelf in (None, here)
    ]
    found.sort(key=lambda book: -sum(word in book.title.lower() for word in words))
    return Books(books=found[:limit])


def _stem(word: str) -> str:
    return word[:-3] if word.endswith("ies") else word


@server.tool(title="List loans", annotations=READ)
def list_loans(
    member_id: Annotated[int, Field(description="The number on the library card. 1042 has loans.")],
    due_within_days: Annotated[int | None, Field(ge=0, description="Leave empty for all loans")] = None,
) -> Loans:
    """List the open loans of one member."""
    last = None if due_within_days is None else date.today() + timedelta(days=due_within_days)
    return Loans(
        loans=[
            Loan(loan_id=number, title=title, due=due, holds=holds)
            for number, (member, title, due, holds, _) in desk.loans.items()
            if member == member_id and (last is None or due <= last)
        ]
    )


@server.tool(title="Renew loan", annotations=ToolAnnotations(read_only_hint=False, destructive_hint=False))
async def renew_loan(
    loan_id: int,
    ctx: Context,
    weeks: Annotated[int | None, Field(ge=1, le=4, description="Leave empty and the server asks you")] = None,
) -> Renewal:
    """Extend the due date of a loan."""
    loan = desk.loans.get(loan_id)
    if loan is None:
        raise ToolError(f"There is no loan {loan_id}.")
    if loan[3]:
        raise ToolError(f"{loan[3]} people are waiting for this book, so it cannot be renewed.")
    if loan[4] == 0:
        raise ToolError("This loan has no renewals left.")
    if weeks is None:
        answer = _reply(ctx, "weeks")
        if answer is None:
            answer = await _ask(ctx, "weeks", f"For how many weeks do you want to renew {loan[1]}?", Weeks)
        if isinstance(answer, InputRequiredResult):
            return answer  # type: ignore[return-value]  # the client asks the person and calls again
        if not answer:
            raise ToolError("Not renewed, because the question was not answered.")
        weeks = Weeks(**answer).weeks
    loan[2] += timedelta(weeks=weeks)
    loan[4] -= 1
    return Renewal(loan_id=loan_id, due=loan[2], renewals_left=loan[4])


def _reply(ctx: Context, key: str) -> dict[str, Any] | None:
    """The answer that came with this call. None when nothing was asked yet, empty when the person said no."""
    if not ctx.input_responses:
        return None
    reply = ctx.input_responses[key]
    return dict(reply.content or {}) if reply.action == "accept" else {}


async def _ask(ctx: Context, key: str, question: str, form: type[BaseModel]) -> dict[str, Any] | InputRequiredResult:
    """Ask the person. On a modern connection the tool ends here, and runs again with the answer."""
    request = ctx.request_context  # None inside a task, and only a modern connection has tasks
    if request is not None and request.protocol_version < MODERN:
        answer = await ctx.elicit(question, response_type=form)
        return answer.data.model_dump() if answer.action == "accept" else {}
    params = ElicitRequestFormParams(message=question, requested_schema=form.model_json_schema())
    ask = ElicitRequest(method="elicitation/create", params=params)
    return InputRequiredResult(result_type="input_required", input_requests={key: ask})


@server.tool(title="Cancel hold", annotations=ToolAnnotations(read_only_hint=False, destructive_hint=True))
def cancel_hold(hold_id: Annotated[int, Field(description="51 and 52 exist")]) -> str:
    """Remove a hold. This cannot be undone."""
    title = desk.holds.pop(hold_id, None)
    if title is None:
        raise ToolError(f"There is no hold {hold_id}.")
    return f"The hold on {title} is cancelled."


@server.tool(title="Cover image", annotations=READ)
def cover_image(isbn: str) -> Image:
    """Return the cover of a book as an image."""
    if not any(book[2] == isbn for book in CATALOGUE):
        raise ToolError(f"There is no book with ISBN {isbn}.")
    return Image(data=draw_cover(isbn), format="png")


def draw_cover(isbn: str, width: int = 160, height: int = 240) -> bytes:
    """A plain drawing, different for each book. A PNG made by hand, so no image library is needed."""
    seed = zlib.crc32(isbn.encode())
    paper = (60 + seed % 120, 60 + (seed >> 8) % 120, 60 + (seed >> 16) % 120)
    ink = tuple(min(255, c + 90) for c in paper)
    band, step = 40 + seed % 90, 14 + (seed >> 4) % 14
    rows = bytearray()
    for y in range(height):
        rows.append(0)
        for x in range(width):
            on = x < 12 or (band < y < band + 6) or (y > height // 2 and (x + y) % step < 4 and 24 < x < width - 12)
            rows += bytes(ink if on else paper)

    def chunk(name: bytes, body: bytes) -> bytes:
        return struct.pack(">I", len(body)) + name + body + struct.pack(">I", zlib.crc32(name + body))

    head = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", head) + chunk(b"IDAT", zlib.compress(bytes(rows))) + chunk(b"IEND", b"")
    )


@server.tool(title="Yearly report", annotations=READ)
async def yearly_report(
    ctx: Context, year: int, seconds: Annotated[float, Field(ge=0, le=120, description="How long it takes")] = 6
) -> str:
    """Build a report. Slow, and sends progress."""
    steps = 6
    for step in range(steps):
        await ctx.report_progress(step, steps, f"month {step * 2 + 1} and {step * 2 + 2}")
        await asyncio.sleep(seconds / steps)
    return f"In {year}, members borrowed {4000 + year % 100 * 37} books and returned all but {year % 9 + 2}."


class Move(BaseModel):
    move: bool = Field(description="Yes puts the book back on its own shelf")


class ShelfCheck(BaseModel):
    shelves: int
    books: int
    moved: list[str]


@server.tool(
    title="Check shelves",
    annotations=ToolAnnotations(read_only_hint=False, destructive_hint=False),
    task=TaskConfig(mode="optional", poll_interval=timedelta(seconds=1)),
)
async def check_shelves(
    ctx: Context, seconds: Annotated[float, Field(ge=0, le=600, description="How long it takes")] = 8
) -> ShelfCheck:
    """Compare each shelf with the catalogue. Slow, so it runs as a task when the client can do that. Asks once."""
    shelves = ("fiction", "science", "history", "travel")
    answer = _reply(ctx, "move")
    # A task ends when it asks, and starts again with the answer. So the second run goes on where the first one asked.
    for number, shelf in enumerate(shelves):
        if answer is not None and number < 2:
            continue
        await ctx.report_progress(number, len(shelves), f"Shelf {number + 1} of {len(shelves)}: {shelf}")
        await asyncio.sleep(seconds / len(shelves))
        if number == 1 and answer is None:
            asked = await _ask(ctx, "move", "In Patagonia is on the science shelf. Move it to travel?", Move)
            if isinstance(asked, InputRequiredResult):
                return asked  # type: ignore[return-value]
            answer = asked
    moved = ["In Patagonia"] if answer and answer.get("move") else []
    return ShelfCheck(shelves=len(shelves), books=sum(book[4] for book in CATALOGUE), moved=moved)


@server.resource("library://rules", title="Loan rules", mime_type="text/plain")
def rules() -> str:
    """How long a loan lasts."""
    return "A loan lasts 3 weeks.\nYou can renew it 2 times, unless another member waits for the book.\n"


@server.resource("library://opening-hours", title="Opening hours", mime_type="application/json")
def opening_hours() -> dict[str, str]:
    """When the desk is open."""
    return {"monday to friday": "09:00 to 18:00", "saturday": "10:00 to 16:00", "sunday": "closed"}


@server.resource("library://books/{isbn}", title="One book", mime_type="application/json")
def one_book(isbn: str) -> dict[str, Any]:
    """The catalogue entry of a book."""
    for title, author, number, subject, here in CATALOGUE:
        if number == isbn:
            return {"title": title, "author": author, "isbn": number, "subject": subject, "on_shelf": here}
    raise ValueError(f"There is no book with ISBN {isbn}.")


@server.prompt(title="Recommend a book")
def recommend_a_book(subject: Annotated[str, Field(description="fiction, science, history or travel")]) -> str:
    """Ask for one book on a subject that is on the shelf."""
    return f"Recommend one {subject} book that is on the shelf now. Search the catalogue first."


@server.prompt(title="Overdue letter")
def overdue_letter(loan_id: str, tone: Annotated[str, Field(description="For example friendly")] = "friendly") -> str:
    """Write to a member about a late book."""
    return f"Write a short, {tone} letter to the member with loan {loan_id}. Ask for the book back."


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--http", action="store_true", help="use Streamable HTTP in place of stdio")
    parser.add_argument("--port", type=int, default=8000)
    options = parser.parse_args()
    if options.http:
        server.run(transport="http", host="127.0.0.1", port=options.port, show_banner=False)
    else:
        server.run(show_banner=False)


if __name__ == "__main__":
    main()
