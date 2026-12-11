# Architecture

MiniCode-Py is deliberately small at the boundaries: providers produce one typed
`ModelReply`, tools consume validated Pydantic arguments, and the runtime emits
structured events.

```mermaid
flowchart TD
    CLI[Rich CLI or Textual TUI] --> Runtime[AgentRuntime async loop]
    Runtime --> Provider[ModelProvider]
    Runtime --> Registry[ToolRegistry]
    Registry --> Files[Workspace file tools]
    Registry --> Shell[Foreground and background shell tools]
    Registry --> Memory[Memory and Skill tools]
    Registry --> Subagents[Read-only subagents]
    Runtime --> Sessions[Append-only JSONL sessions]
    Runtime --> Context[Context accounting and compaction]
    Memory --> FTS[SQLite FTS5]
    Sessions --> SessionFTS[SQLite session FTS5]
```

## Request lifecycle

1. `AgentRuntime` builds a stable system prompt and ordered tool schema prefix.
2. `PromptCacheTracker` fingerprints that prefix with SHA-256.
3. The provider returns a typed reply. Explicitly retryable `ProviderError`
   instances use bounded exponential backoff; permanent errors stop immediately.
4. Tool calls pass through registry lookup and Pydantic validation.
5. Mutating tools call `ToolContext.authorize`. Denials are structured warnings,
   not exceptions that silently bypass approval.
6. Tool results are recorded as JSONL events and sent back to the provider between
   `UNTRUSTED_TOOL_OUTPUT_START/END` markers.
7. Large results are externalized to project-local artifacts. When the provider
   reports a high context ratio, deterministic compaction preserves recent and
   error messages.
8. A final event includes provider usage, prompt fingerprint, and cache metrics.

## Ownership boundaries

- `workspace.py` is the only path containment boundary.
- `permissions.py` decides allow/prompt/deny and blocks dangerous shell patterns.
- `tools/files.py` owns diff-producing file mutation.
- `tools/shell.py` owns foreground process lifecycle; `background.py` owns tracked
  asynchronous process lifecycle.
- `sessions.py` keeps JSONL as the source of truth and maintains a derived FTS5
  search index.
- `memory.py` keeps pending/approved/rejected long-term memories; only approved
  records enter the FTS5 index.
- `subagents.py` enforces the three-worker limit and read-only registry.

No child agent receives `write_file`, `replace_text`, shell, background, MCP, or
subagent-management tools. There is no nested-agent or worktree-writer path.
