"""A model that plays a script. Tests use it, and the app offers it as "Scripted demo".

It is not a language model. It needs no key and no network.
"""

from __future__ import annotations

import asyncio
import json
import re
from collections.abc import AsyncIterator, Callable
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult

Script = Callable[[list[BaseMessage], list[str]], AIMessage | Exception]

QUESTIONS = (
    "Is Invisible Cities on the shelf?",
    "Which of my loans are due this week? Renew the ones nobody is waiting for. I am member 1042.",
    "Renew loan 902.",
    "Build the report for 2025.",
    "Check the shelves.",
    "What does it cost to bring Invisible Cities back 4 days late? I am member 1042.",
)


class ScriptedModel(BaseChatModel):
    script: Script
    tools: list[str] = []
    pause: float = 0.0  # seconds before the first word
    word_pause: float = 0.0
    fail_after_words: int | None = None  # for tests: break in the middle of a stream

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools: Any, **_: Any) -> ScriptedModel:
        return self.model_copy(update={"tools": [getattr(t, "name", "") for t in tools]})

    def _next(self, messages: list[BaseMessage]) -> AIMessage:
        reply = self.script(messages, self.tools)
        if isinstance(reply, Exception):
            raise reply
        return reply

    def _generate(self, messages: list[BaseMessage], stop=None, run_manager=None, **_: Any) -> ChatResult:
        return ChatResult(generations=[ChatGeneration(message=self._next(messages))])

    async def _astream(
        self, messages: list[BaseMessage], stop=None, run_manager=None, **_: Any
    ) -> AsyncIterator[ChatGenerationChunk]:
        reply = self._next(messages)
        await asyncio.sleep(self.pause)
        for number, word in enumerate(re.findall(r"\s*\S+\s*$|\s*\S+", reply.text)):
            if self.fail_after_words is not None and number >= self.fail_after_words:
                raise ConnectionError("the stream broke")
            yield ChatGenerationChunk(message=AIMessageChunk(content=word))
            await asyncio.sleep(self.word_pause)
        if reply.tool_calls:
            chunks = [
                {"name": c["name"], "args": json.dumps(c["args"]), "id": c["id"], "index": i, "type": "tool_call_chunk"}
                for i, c in enumerate(reply.tool_calls)
            ]
            yield ChatGenerationChunk(message=AIMessageChunk(content="", tool_call_chunks=chunks))


def lines(*replies: AIMessage | Exception) -> Script:
    """A script that says one reply after the other, counted over the whole conversation."""

    def script(messages: list[BaseMessage], _tools: list[str]) -> AIMessage | Exception:
        return replies[sum(isinstance(m, AIMessage) for m in messages)]

    return script


def use(name: str, arguments: dict[str, Any], call_id: str = "1", text: str = "") -> AIMessage:
    return AIMessage(text, tool_calls=[{"name": name, "args": arguments, "id": call_id}])


# The demo -----------------------------------------------------------------------------------------------------


def demo() -> ScriptedModel:
    return ScriptedModel(script=demo_script, pause=0.6, word_pause=0.02)


def demo_script(messages: list[BaseMessage], tools: list[str]) -> AIMessage:
    """Fixed rules for the library desk. The answers use what the tools really returned."""
    start = max((i for i, m in enumerate(messages) if isinstance(m, HumanMessage)), default=0)
    question = messages[start].text if messages else ""
    done = [m for m in messages[start + 1 :] if isinstance(m, ToolMessage)]
    names = {tool.rpartition("__")[2]: tool for tool in reversed(tools)}  # the first server wins

    def call(name: str, **arguments: Any) -> AIMessage | None:
        return use(names[name], arguments, f"call-{len(messages)}") if name in names else None

    reply: AIMessage | None = None
    lower = question.lower()
    if (late := re.search(r"bring (.+?) back (\d+) days? late\D*(\d{4})", question)) and "read_skill" in tools:
        reply = _late(messages, done, late[1], int(late[2]), int(late[3]), call)
    elif number := re.search(r"\brenew loan (\d+)", lower):
        reply = _after(done, _renewed) if done else call("renew_loan", loan_id=int(number[1]))
    elif number := re.search(r"\bcancel hold (\d+)", lower):
        reply = _after(done, str) if done else call("cancel_hold", hold_id=int(number[1]))
    elif "loans" in lower and (number := re.search(r"\b(\d{4})\b", question)):
        reply = _loans(done, int(number[1]), "renew" in lower, call)
    elif year := re.search(r"report\D*(\d{4})", lower):
        reply = _after(done, str) if done else call("yearly_report", year=int(year[1]))
    elif "check the shelves" in lower:
        reply = _after(done, _checked) if done else call("check_shelves")
    elif subject := re.search(r"recommend one (fiction|science|history|travel) book", lower):
        reply = _after(done, _pick) if done else call("search_books", query="the in", subject=subject[1], on_shelf=True)
    elif title := re.search(r"is (.+?) on the shelf", question, re.IGNORECASE):
        reply = _after(done, lambda t: _shelf(t, title[1])) if done else call("search_books", query=title[1], limit=3)
    if reply is None:
        known = "\n".join(f"- {q}" for q in QUESTIONS)
        reply = AIMessage(
            "I am a script, not a language model. With the library desk connected, I know these questions:\n\n"
            f"{known}\n\nChoose another model at the bottom left to ask anything."
        )
    return reply


def _after(done: list[ToolMessage], say: Callable[[str], str]) -> AIMessage:
    last = done[-1]
    if last.status == "error":
        return AIMessage(
            "I left it as it is. You declined." if "declined" in last.text else f"That failed: {last.text}"
        )
    return AIMessage(say(last.text))


def _renewed(text: str) -> str:
    result = json.loads(text)
    return f"Done. Loan {result['loan_id']} is now due on {result['due']}."


def _checked(text: str) -> str:
    result = json.loads(text)
    moved = " and ".join(f"**{title}**" for title in result["moved"])
    said = f"I moved {moved} to its own shelf." if moved else "I moved nothing."
    return f"I checked {result['shelves']} shelves with {result['books']} books. {said}"


def _pick(text: str) -> str:
    books = json.loads(text)["books"]
    return f"**{books[0]['title']}** by {books[0]['author']}. It is on the shelf." if books else "I found no book."


def _shelf(text: str, title: str) -> str:
    books = json.loads(text)["books"]
    asked = next((b for b in books if b["title"].lower() == title.lower()), None)
    others = [f"**{b['title']}**" for b in books if b["on_shelf"] and b is not asked]
    if asked is None:
        first = f"The catalogue has no book with the title {title}."
    elif asked["on_shelf"]:
        first = f"Yes, **{asked['title']}** is on the shelf."
    else:
        first = "No, it is on loan right now."
    if not others:
        return first
    return f"{first} {' and '.join(others)} {'is' if len(others) == 1 else 'are'} on the shelf."


def _loans(
    done: list[ToolMessage], member: int, renew: bool, call: Callable[..., AIMessage | None]
) -> AIMessage | None:
    if not done:
        return call("list_loans", member_id=member, due_within_days=7)
    if done[0].status == "error":
        return _after(done[:1], str)
    loans = json.loads(done[0].text)["loans"]
    free = [loan for loan in loans if not loan["holds"]]
    if len(done) == 1:
        said = [f"{len(loans)} of your loans are due this week." if len(loans) != 1 else "One loan is due this week."]
        said += [
            f"{loan['holds']} people are waiting for **{loan['title']}**, so that one has to go back."
            for loan in loans
            if loan["holds"]
        ]
        ask = call("renew_loan", loan_id=free[0]["loan_id"], weeks=3) if renew and free else None
        if ask:
            said.append(f"I can renew **{free[0]['title']}** for three weeks.")
            return AIMessage(" ".join(said), tool_calls=ask.tool_calls)
        return AIMessage(" ".join(said))
    if done[1].status == "error" and "declined" in done[1].text:
        return AIMessage(f"I did not renew it. **{free[0]['title']}** is still due on {free[0]['due']}.")
    if done[1].status == "error":
        return _after(done, str)
    return AIMessage(f"Done. **{free[0]['title']}** is now due on {json.loads(done[1].text)['due']}.")


def _late(
    messages: list[BaseMessage], done: list[ToolMessage], title: str, days: int, member: int, call: Callable[..., Any]
) -> AIMessage | None:
    """Use the skill late-return of a server: load it, look up the loan, read the fee table, work out the fee."""
    skill = _offered_skill(messages, "late-return")
    if skill is None:
        return None
    where = {"server": skill["server"], "uri": skill["uri"]}
    if not done:
        return use("read_skill", where, f"call-{len(messages)}", "The library desk has a skill for this.")
    if done[0].status == "error":
        return AIMessage(f"I did not load the skill, so I cannot work out the fee. {done[0].text}")
    if len(done) == 1:
        return call("list_loans", member_id=member)
    if done[1].status == "error":
        return _after(done[:2], str)
    loans = json.loads(done[1].text)["loans"]
    loan = next((loan for loan in loans if loan["title"].lower() == title.lower()), None)
    if loan is None:
        return AIMessage(f"Member {member} has no loan of {title}.")
    if len(done) == 2:
        file = {"server": skill["server"], "skill": skill["uri"], "path": "references/fees.md"}
        return use("read_skill_file", file, f"call-{len(messages)}")
    if done[2].status == "error":
        return _after(done, str)
    rows = re.findall(r"^\|([^|]+)\|\s*([\d.]+)\s*\|\s*([\d.]+)\s*\|", done[2].text, re.MULTILINE)
    row = next((r for r in rows if ("holds" in r[0].lower()) == bool(loan["holds"])), None)
    if row is None:
        return AIMessage("The fee table of the skill is not in the form that I know.")
    each, limit = float(row[1]), float(row[2])
    fee = min(days * each, limit)
    why = f"{loan['holds']} people wait for it, so each day costs {each:.2f}" if loan["holds"] else f"{each:.2f} a day"
    said = f"**{fee:.2f}**. **{loan['title']}** is due on {loan['due']}. {days} days late: {why}, at most {limit:.2f}."
    if not loan["holds"]:
        said += " A renewal before the due date costs nothing."
    return AIMessage(f"{said}\n\nI used the skill late-return of the server {skill['server']}.")


def _offered_skill(messages: list[BaseMessage], name: str) -> dict[str, str] | None:
    """The app lists the skills in the system message, one JSON object on each line."""
    for message in messages:
        if isinstance(message, SystemMessage):
            for line in message.text.splitlines():
                if line.startswith("{"):
                    found = json.loads(line)
                    if found.get("name") == name:
                        return found
    return None
