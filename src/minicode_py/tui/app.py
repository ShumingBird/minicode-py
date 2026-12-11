from __future__ import annotations

from typing import ClassVar

from textual import on, work
from textual.app import App, ComposeResult
from textual.widgets import Footer, Header, Input, Static

from minicode_py.models import EventType
from minicode_py.runtime import AgentRuntime


class MiniCodeApp(App[None]):
    TITLE = "MiniCode-Py"
    SUB_TITLE = "Python coding-agent runtime"
    CSS = """
    #transcript { height: 1fr; padding: 1 2; overflow-y: auto; }
    #status { height: 1; padding: 0 2; background: $panel; }
    #prompt { dock: bottom; }
    """
    BINDINGS: ClassVar = [("ctrl+c", "quit", "Quit")]

    def __init__(self, runtime: AgentRuntime | None = None) -> None:
        super().__init__()
        self.runtime = runtime
        self._lines: list[str] = []

    def compose(self) -> ComposeResult:
        yield Header()
        yield Static("MiniCode-Py is ready.", id="transcript")
        yield Static("Ready", id="status")
        yield Input(placeholder="Describe a coding task", id="prompt")
        yield Footer()

    @on(Input.Submitted)
    def handle_prompt(self, event: Input.Submitted) -> None:
        prompt = event.value.strip()
        if not prompt:
            return
        event.input.clear()
        self._append(f"You: {prompt}")
        if self.runtime is None:
            self._append("System: No model provider is configured.")
            return
        self.query_one("#status", Static).update("Running")
        self.process_task(prompt)

    @work(exclusive=True)
    async def process_task(self, prompt: str) -> None:
        assert self.runtime is not None
        async for event in self.runtime.run(prompt):
            if event.type is EventType.TOOL_CALL and event.tool_call is not None:
                self._append(f"Tool: {event.tool_call.name}")
            elif event.type is EventType.TOOL_RESULT and event.tool_result is not None:
                self._append(f"Result: {event.tool_result.summary}")
            elif event.type is EventType.FINAL:
                self._append(f"Agent: {event.content}")
            elif event.type is EventType.ERROR:
                self._append(f"Error: {event.content}")
        self.query_one("#status", Static).update("Ready")

    def _append(self, line: str) -> None:
        self._lines.append(line)
        self.query_one("#transcript", Static).update("\n\n".join(self._lines))
