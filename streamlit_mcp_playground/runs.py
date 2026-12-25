"""One chat turn as a list of events. Pages read the list, so a page run can never start a turn again."""

from __future__ import annotations

from dataclasses import replace

from langchain_core.messages import AIMessage, BaseMessage, ToolMessage

from .clock import Clock
from .types import (
    AskClosed,
    AskOpened,
    Attachment,
    ModelStep,
    ModelStepChanged,
    RunEvent,
    RunFailed,
    RunFinished,
    TextDelta,
    ToolCall,
    ToolCallChanged,
    TurnView,
)


class Run:
    """The events of one turn. Only the background loop adds to it."""

    def __init__(self, run_id: str, question: str, attachment: Attachment | None = None) -> None:
        self.id, self.question, self.attachment = run_id, question, attachment
        self.events: list[RunEvent] = []
        self.clock = Clock()
        self._seen: tuple[int, TurnView] | None = None
        self._elapsed: int | None = None

    @property
    def active(self) -> bool:
        return not (self.events and isinstance(self.events[-1], RunFinished | RunFailed))

    def add(self, event: RunEvent) -> None:
        if not self.active:
            return  # nothing may follow the end of a turn
        if isinstance(event, RunFinished | RunFailed):
            self._elapsed = self.clock.ms
        self.events.append(event)

    def view(self) -> TurnView:
        count = len(self.events)
        if self._seen is None or self._seen[0] != count:
            self._seen = count, fold(self.id, self.question, self.attachment, self.events[:count])
        return replace(self._seen[1], elapsed_ms=self.clock.ms if self._elapsed is None else self._elapsed)


def fold(run_id: str, question: str, attachment: Attachment | None, events: list[RunEvent]) -> TurnView:
    """What the events add up to."""
    steps: dict[str, ModelStep | ToolCall] = {}
    texts: dict[str, list[str]] = {}
    asks: dict[str, AskOpened] = {}
    turn = TurnView(run_id, question, attachment)
    for event in events:
        match event:
            case TextDelta():
                texts.setdefault(event.step, []).append(event.text)
            case ModelStepChanged():
                steps[event.step.id] = event.step
            case ToolCallChanged():
                steps[event.call.id] = event.call
            case AskOpened():
                asks[event.ask.id] = event
            case AskClosed():
                asks.pop(event.ask_id, None)
            case RunFinished():
                turn = replace(turn, status="stopped" if event.stopped else "done")
            case RunFailed():
                turn = replace(turn, status="failed", error=event.error)
    said = tuple(text for parts in texts.values() if (text := "".join(parts)).strip())
    return replace(turn, steps=tuple(steps.values()), texts=said, asks=tuple(a.ask for a in asks.values()))


def closed_history(
    messages: list[BaseMessage], results: dict[str, ToolMessage], unfinished_text: str = ""
) -> list[BaseMessage]:
    """The messages of a turn in a form that a provider accepts, also after a stop or a failure.

    Each tool call needs an answer. A call without one gets a short note.
    """
    answered = {m.tool_call_id for m in messages if isinstance(m, ToolMessage)}
    done: list[BaseMessage] = []
    for message in messages:
        done.append(message)
        if isinstance(message, AIMessage):
            for call in [*message.tool_calls, *message.invalid_tool_calls]:
                if call["id"] not in answered:
                    note = ToolMessage("This call did not finish.", tool_call_id=call["id"], status="error")
                    done.append(results.get(call["id"], note))
    if unfinished_text.strip():
        done.append(AIMessage(unfinished_text))
    return done
