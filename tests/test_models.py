from minicode_py.models import (
    EventType,
    RuntimeEvent,
    ToolCall,
    ToolResult,
    ToolStatus,
)


def test_tool_result_exposes_recovery_contract() -> None:
    result = ToolResult.error(
        "File does not exist",
        code="not_found",
        next_actions=["Check the path", "Search for the file"],
    )

    assert result.status is ToolStatus.ERROR
    assert result.summary == "File does not exist"
    assert result.next_actions == ["Check the path", "Search for the file"]
    assert result.metadata["code"] == "not_found"
    assert result.retryable is True


def test_runtime_event_round_trips_tool_call() -> None:
    call = ToolCall(id="call-1", name="read_file", arguments={"path": "README.md"})
    event = RuntimeEvent(type=EventType.TOOL_CALL, tool_call=call)

    restored = RuntimeEvent.model_validate_json(event.model_dump_json())

    assert restored == event
