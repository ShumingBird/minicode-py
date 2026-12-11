"""Native three-column desktop workbench for MiniCode-Py.

The UI is intentionally thin: execution, sessions, permissions and tools stay in
the shared runtime.  Secrets are resolved in memory and, on Windows, persisted
only through Credential Manager.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import queue
import threading
import tkinter as tk
from dataclasses import dataclass
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Any, ClassVar

from minicode_py.cli import _build_runtime
from minicode_py.config import ConfigError
from minicode_py.credentials import (
    CredentialStore,
    CredentialStoreError,
    default_credential_store,
)
from minicode_py.models import EventType, RuntimeEvent
from minicode_py.paths import data_home
from minicode_py.permissions import ActionRequest, PermissionMode


@dataclass
class _Approval:
    request: ActionRequest
    completed: threading.Event
    approved: bool = False
    session_allowed: bool = False


class RuntimeFactory:
    """Desktop adapter that assembles the shared runtime without storing secrets."""

    def __init__(self, credential_store: CredentialStore) -> None:
        self.credential_store = credential_store

    def build(
        self,
        workspace: Path,
        *,
        api_key: str,
        provider: str,
        base_url: str | None,
        model: str | None,
        profile: str,
        approver: Any,
        cancel_event: threading.Event | None,
        auto_approve: bool = False,
        permission_mode: PermissionMode | None = None,
    ) -> Any:
        return _build_runtime(
            workspace,
            auto_approve=auto_approve,
            permission_mode=permission_mode,
            approver=approver,
            api_key=api_key,
            provider=provider,
            base_url=base_url,
            model=model,
            profile=profile,
            credential_store=self.credential_store,
            prefer_credentials=True,
            cancel_event=cancel_event,
        )


class DesktopApp:
    """A responsive Tkinter coding workbench backed by :class:`AgentRuntime`."""

    PROVIDERS: ClassVar[dict[str, tuple[str, str, str, str]]] = {
        "DeepSeek": ("deepseek", "https://api.deepseek.com", "deepseek-chat", "DEEPSEEK_API_KEY"),
        "OpenAI": ("openai", "https://api.openai.com/v1", "gpt-4o-mini", "OPENAI_API_KEY"),
        "自定义 OpenAI-compatible": ("custom", "", "", "OPENAI_API_KEY"),
    }

    def __init__(self, workspace: Path) -> None:
        self.workspace = workspace.resolve()
        self.credential_store: CredentialStore = default_credential_store()
        self.runtime_factory = RuntimeFactory(self.credential_store)
        self._events: queue.Queue[tuple[str, Any]] = queue.Queue()
        self._worker: threading.Thread | None = None
        self._cancel_event: threading.Event | None = None
        self._running = False
        self._session_allowed: set[str] = set()
        self._last_task = ""

        self.root = tk.Tk()
        self.provider_var = tk.StringVar(value="DeepSeek")
        self.base_url_var = tk.StringVar()
        self.model_var = tk.StringVar()
        self.profile_var = tk.StringVar(value="default")
        self.key_var = tk.StringVar()
        self.key_status_var = tk.StringVar()
        self.theme_var = tk.StringVar(value="dark")
        self.permission_var = tk.StringVar(value="default")
        self._load_settings()
        self.root.title("MiniCode-Py  ·  Coding Workbench")
        self.root.geometry("1420x860")
        self.root.minsize(980, 620)
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self._setup_theme()
        self._build_widgets()
        if self.theme_var.get() == "light":
            self.root.configure(bg="#f4f7fb")
            self.transcript.configure(bg="#ffffff", fg="#1f2937", insertbackground="#1f2937")
        self._refresh_key_status()
        self.root.after(100, self._poll_events)

    def _setup_theme(self) -> None:
        self.colors = {
            "bg": "#0f172a",
            "panel": "#111c31",
            "panel2": "#16243d",
            "text": "#e5edf7",
            "muted": "#8fa5bf",
            "blue": "#4f8cff",
            "green": "#38d39f",
            "orange": "#f6ad55",
            "red": "#fb7185",
        }
        self.root.configure(bg=self.colors["bg"])
        style = ttk.Style(self.root)
        with contextlib.suppress(tk.TclError):
            style.theme_use("clam")
        style.configure("TFrame", background=self.colors["bg"])
        style.configure("Panel.TFrame", background=self.colors["panel"])
        style.configure(
            "TLabel",
            background=self.colors["bg"],
            foreground=self.colors["text"],
            font=("Segoe UI", 10),
        )
        style.configure("Muted.TLabel", foreground=self.colors["muted"])
        style.configure(
            "Title.TLabel", font=("Segoe UI", 16, "bold"), foreground=self.colors["text"]
        )
        style.configure("TButton", padding=(10, 6), font=("Segoe UI", 10))
        style.configure("Accent.TButton", background=self.colors["blue"], foreground="white")
        style.map("Accent.TButton", background=[("active", "#6aa0ff")])
        style.configure("Danger.TButton", foreground=self.colors["red"])
        style.configure(
            "TLabelframe", background=self.colors["panel"], foreground=self.colors["muted"]
        )
        style.configure(
            "TLabelframe.Label", background=self.colors["panel"], foreground=self.colors["muted"]
        )
        style.configure(
            "TEntry", fieldbackground=self.colors["panel2"], foreground=self.colors["text"]
        )
        style.configure(
            "TCombobox", fieldbackground=self.colors["panel2"], foreground=self.colors["text"]
        )

    def _build_widgets(self) -> None:
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(1, weight=1)
        header = ttk.Frame(self.root, padding=(18, 14, 18, 10))
        header.grid(row=0, column=0, sticky="ew")
        header.columnconfigure(1, weight=1)
        ttk.Label(header, text="MiniCode-Py", style="Title.TLabel").grid(
            row=0, column=0, sticky="w"
        )
        self.workspace_var = tk.StringVar(value=str(self.workspace))
        ttk.Label(header, textvariable=self.workspace_var, style="Muted.TLabel").grid(
            row=0, column=1, padx=22, sticky="w"
        )
        ttk.Button(header, text="选择工作区", command=self._choose_workspace).grid(row=0, column=2)
        ttk.Button(header, text="设置", command=self._open_settings).grid(
            row=0, column=3, padx=(8, 0)
        )
        ttk.Button(header, text="浅色主题", command=self._toggle_theme).grid(
            row=0, column=4, padx=(8, 0)
        )

        columns = ttk.Panedwindow(self.root, orient=tk.HORIZONTAL)
        columns.grid(row=1, column=0, sticky="nsew", padx=14, pady=(0, 14))
        left = ttk.Frame(columns, style="Panel.TFrame", padding=14)
        center = ttk.Frame(columns, style="Panel.TFrame", padding=14)
        right = ttk.Frame(columns, style="Panel.TFrame", padding=14)
        columns.add(left, weight=1)
        columns.add(center, weight=4)
        columns.add(right, weight=1)
        self._build_left(left)
        self._build_center(center)
        self._build_right(right)

    def _build_left(self, parent: ttk.Frame) -> None:
        parent.columnconfigure(0, weight=1)
        parent.rowconfigure(2, weight=1)
        ttk.Label(parent, text="工作区", style="Muted.TLabel").grid(row=0, column=0, sticky="w")
        ttk.Label(parent, textvariable=self.workspace_var, wraplength=220).grid(
            row=1, column=0, pady=(4, 18), sticky="w"
        )
        ttk.Label(parent, text="最近会话", style="Muted.TLabel").grid(row=2, column=0, sticky="nw")
        self.sessions = tk.Listbox(
            parent,
            height=8,
            bg=self.colors["panel2"],
            fg=self.colors["text"],
            relief="flat",
            highlightthickness=0,
        )
        self.sessions.grid(row=3, column=0, sticky="nsew", pady=(6, 12))
        self.sessions.insert(tk.END, "当前会话  ·  新建")
        ttk.Button(parent, text="+ 新建会话", command=self._new_session).grid(
            row=4, column=0, sticky="ew", pady=3
        )
        ttk.Button(parent, text="恢复 / 分叉", command=self._restore_session).grid(
            row=5, column=0, sticky="ew", pady=3
        )
        ttk.Separator(parent).grid(row=6, column=0, sticky="ew", pady=14)
        for label, command in (
            ("Memory", self._show_info),
            ("Skills", self._show_info),
            ("权限模式", self._open_settings),
        ):
            ttk.Button(parent, text=label, command=command).grid(
                row=7 + (0 if label == "Memory" else 1 if label == "Skills" else 2),
                column=0,
                sticky="ew",
                pady=3,
            )

    def _build_center(self, parent: ttk.Frame) -> None:
        parent.columnconfigure(0, weight=1)
        parent.rowconfigure(1, weight=1)
        parent.rowconfigure(2, weight=0)
        ttk.Label(parent, text="对话", style="Title.TLabel").grid(
            row=0, column=0, sticky="w", pady=(0, 8)
        )
        transcript_frame = ttk.Frame(parent, style="Panel.TFrame")
        transcript_frame.grid(row=1, column=0, sticky="nsew")
        transcript_frame.columnconfigure(0, weight=1)
        transcript_frame.rowconfigure(0, weight=1)
        self.transcript = tk.Text(
            transcript_frame,
            wrap=tk.WORD,
            state=tk.DISABLED,
            bg="#0b1324",
            fg=self.colors["text"],
            insertbackground="white",
            relief="flat",
            padx=14,
            pady=14,
            font=("Segoe UI", 10),
        )
        self.transcript.grid(row=0, column=0, sticky="nsew")
        scroll = ttk.Scrollbar(transcript_frame, command=self.transcript.yview)
        scroll.grid(row=0, column=1, sticky="ns")
        self.transcript.configure(yscrollcommand=scroll.set)
        self.transcript.tag_configure("user", foreground="#8ab4ff")
        self.transcript.tag_configure("agent", foreground="#b7f7dc")
        self.transcript.tag_configure("tool", foreground="#f6c177")
        self.transcript.tag_configure("error", foreground="#fb7185")
        self.transcript.tag_configure("approval", foreground="#f6ad55")
        compose = ttk.Frame(parent, style="Panel.TFrame", padding=(0, 12, 0, 0))
        compose.grid(row=2, column=0, sticky="ew")
        compose.columnconfigure(0, weight=1)
        self.prompt = tk.Text(
            compose,
            height=4,
            wrap=tk.WORD,
            bg=self.colors["panel2"],
            fg=self.colors["text"],
            insertbackground="white",
            relief="flat",
            padx=10,
            pady=8,
            font=("Segoe UI", 10),
        )
        self.prompt.grid(row=0, column=0, sticky="ew")
        self.prompt.bind("<Control-Return>", lambda _e: self._start_task())
        self.prompt.bind("<Escape>", lambda _e: self._stop_task())
        actions = ttk.Frame(compose, style="Panel.TFrame")
        actions.grid(row=1, column=0, sticky="ew", pady=(8, 0))
        self.status_var = tk.StringVar(value="就绪 · Ctrl+Enter 发送")
        ttk.Label(actions, textvariable=self.status_var, style="Muted.TLabel").pack(side=tk.LEFT)
        ttk.Button(actions, text="清空", command=lambda: self.prompt.delete("1.0", tk.END)).pack(
            side=tk.RIGHT, padx=(8, 0)
        )
        self.stop_button = ttk.Button(
            actions, text="停止", style="Danger.TButton", command=self._stop_task, state=tk.DISABLED
        )
        self.stop_button.pack(side=tk.RIGHT, padx=8)
        self.retry_button = ttk.Button(
            actions, text="重试", command=self._retry_task, state=tk.DISABLED
        )
        self.retry_button.pack(side=tk.RIGHT, padx=8)
        ttk.Button(actions, text="复制诊断", command=self._copy_diagnostic).pack(
            side=tk.RIGHT, padx=8
        )
        self.run_button = ttk.Button(
            actions, text="运行 Agent", style="Accent.TButton", command=self._start_task
        )
        self.run_button.pack(side=tk.RIGHT)

    def _build_right(self, parent: ttk.Frame) -> None:
        parent.columnconfigure(0, weight=1)
        ttk.Label(parent, text="运行检查器", style="Title.TLabel").grid(
            row=0, column=0, sticky="w", pady=(0, 14)
        )
        self.inspector_vars = {
            name: tk.StringVar(value=value)
            for name, value in (
                ("provider", "Provider  ·  未配置"),
                ("model", "模型  ·  —"),
                ("permission", "权限  ·  默认审批"),
                ("runtime", "状态  ·  就绪"),
                ("tokens", "Token  ·  —"),
                ("cache", "缓存  ·  —"),
            )
        }
        for index, key in enumerate(self.inspector_vars, 1):
            ttk.Label(parent, textvariable=self.inspector_vars[key], wraplength=250).grid(
                row=index, column=0, sticky="w", pady=5
            )
        ttk.Separator(parent).grid(row=7, column=0, sticky="ew", pady=14)
        ttk.Label(parent, text="工具调用", style="Muted.TLabel").grid(row=8, column=0, sticky="w")
        self.tool_timeline = tk.Listbox(
            parent,
            height=12,
            bg=self.colors["panel2"],
            fg=self.colors["text"],
            relief="flat",
            highlightthickness=0,
        )
        self.tool_timeline.grid(row=9, column=0, sticky="nsew", pady=(6, 12))
        parent.rowconfigure(9, weight=1)
        self.modified_var = tk.StringVar(value="修改文件  ·  无")
        ttk.Label(parent, textvariable=self.modified_var, wraplength=250).grid(
            row=10, column=0, sticky="w"
        )

    def run(self) -> None:
        self.root.mainloop()

    def _choose_workspace(self) -> None:
        selected = filedialog.askdirectory(initialdir=str(self.workspace))
        if selected:
            self.workspace = Path(selected).resolve()
            self.workspace_var.set(str(self.workspace))

    def _provider_values(self) -> tuple[str, str, str, str]:
        label = self.provider_var.get() if hasattr(self, "provider_var") else "DeepSeek"
        provider, default_url, default_model, env_name = self.PROVIDERS[label]
        if hasattr(self, "base_url_var"):
            return (
                provider,
                self.base_url_var.get().strip() or default_url,
                self.model_var.get().strip() or default_model,
                env_name,
            )
        return provider, default_url, default_model, env_name

    def _resolve_key(self) -> tuple[str | None, str]:
        provider, base_url, _model, env_name = self._provider_values()
        temporary = self.key_var.get().strip() if hasattr(self, "key_var") else ""
        if temporary:
            return temporary, "本次 UI 输入"
        saved = (
            self.credential_store.get(provider, base_url, self.profile_var.get())
            if base_url
            else None
        )
        if saved:
            return saved, "Windows Credential Manager"
        environment = os.getenv(env_name) or (
            os.getenv("DEEPSEEK_API_KEY") if provider == "deepseek" else None
        )
        return (environment, "环境变量") if environment else (None, "未配置")

    def _refresh_key_status(self) -> None:
        if hasattr(self, "key_status_var"):
            key, source = self._resolve_key()
            suffix = f" · ••••{key[-4:]}" if key else ""
            self.key_status_var.set(f"{source}{suffix}")
            provider, _base_url, model, _ = self._provider_values()
            self.inspector_vars["provider"].set(f"Provider  ·  {provider}")
            self.inspector_vars["model"].set(f"模型  ·  {model or '自定义'}")

    @property
    def _settings_path(self) -> Path:
        return data_home() / "desktop-settings.json"

    def _load_settings(self) -> None:
        try:
            payload = json.loads(self._settings_path.read_text(encoding="utf-8"))
        except (FileNotFoundError, OSError, json.JSONDecodeError):
            return
        if payload.get("provider") in self.PROVIDERS:
            self.provider_var.set(payload["provider"])
        self.base_url_var.set(str(payload.get("base_url", "")))
        self.model_var.set(str(payload.get("model", "")))
        self.profile_var.set(str(payload.get("profile", "default")))
        self.theme_var.set(str(payload.get("theme", "dark")))
        self.permission_var.set(str(payload.get("permission", "default")))

    def _save_settings(self) -> None:
        payload = {
            "provider": self.provider_var.get(),
            "base_url": self.base_url_var.get().strip(),
            "model": self.model_var.get().strip(),
            "profile": self.profile_var.get().strip() or "default",
            "theme": self.theme_var.get(),
            "permission": self.permission_var.get(),
        }
        try:
            path = self._settings_path
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        except OSError:
            # Preference persistence is best effort and must never block task execution.
            return

    def _toggle_theme(self) -> None:
        self.theme_var.set("light" if self.theme_var.get() == "dark" else "dark")
        if self.theme_var.get() == "light":
            self.root.configure(bg="#f4f7fb")
            self.transcript.configure(bg="#ffffff", fg="#1f2937", insertbackground="#1f2937")
        else:
            self.root.configure(bg=self.colors["bg"])
            self.transcript.configure(
                bg="#0b1324", fg=self.colors["text"], insertbackground="white"
            )
        self._save_settings()

    def _start_task(self) -> None:
        task = self.prompt.get("1.0", tk.END).strip()
        if not task or self._running:
            return
        workspace = Path(self.workspace_var.get()).expanduser().resolve()
        if not workspace.is_dir():
            messagebox.showerror("工作区无效", f"目录不存在: {workspace}")
            return
        key, source = self._resolve_key()
        if not key:
            self._open_settings()
            self.status_var.set("请先配置 API Key")
            return
        self.workspace = workspace
        self._last_task = task
        self._running = True
        self._cancel_event = threading.Event()
        provider, base_url, model, _ = self._provider_values()
        profile = self.profile_var.get()
        auto_approve = self.permission_var.get() == "auto"
        self.run_button.configure(state=tk.DISABLED)
        self.stop_button.configure(state=tk.NORMAL)
        self.retry_button.configure(state=tk.DISABLED)
        self.status_var.set("运行中…")
        self.inspector_vars["runtime"].set("状态  ·  运行中")
        self._append_log(f"你  ·  {task}", "user")
        self._worker = threading.Thread(
            target=self._run_task,
            args=(task, key, source, provider, base_url, model, profile, auto_approve),
            daemon=True,
        )
        self._worker.start()

    def _run_task(
        self,
        task: str,
        key: str,
        _source: str,
        provider: str,
        base_url: str,
        model: str,
        profile: str,
        auto_approve: bool,
    ) -> None:
        async def approve(request: ActionRequest) -> bool:
            return await asyncio.to_thread(self._wait_for_approval, request)

        try:
            runtime = self.runtime_factory.build(
                self.workspace,
                api_key=key,
                provider=provider,
                base_url=base_url or None,
                model=model or None,
                profile=profile,
                approver=approve,
                cancel_event=self._cancel_event,
                auto_approve=auto_approve,
                permission_mode=PermissionMode(self.permission_var.get()),
            )
            asyncio.run(self._consume_runtime(runtime, task))
        except ConfigError as exc:
            self._events.put(("error", str(exc)))
        except Exception as exc:
            self._events.put(("error", f"Desktop worker failed: {type(exc).__name__}"))
        finally:
            self._events.put(("done", None))

    async def _consume_runtime(self, runtime: Any, task: str) -> None:
        async for event in runtime.run(task):
            self._events.put(("runtime", event))

    def _wait_for_approval(self, request: ActionRequest) -> bool:
        approval = _Approval(request=request, completed=threading.Event())
        if request.target in self._session_allowed:
            return True
        self._events.put(("approval", approval))
        approval.completed.wait()
        if approval.session_allowed:
            self._session_allowed.add(request.target)
        return approval.approved

    def _poll_events(self) -> None:
        try:
            while True:
                kind, payload = self._events.get_nowait()
                if kind == "runtime":
                    self._render_event(payload)
                elif kind == "approval":
                    self._show_approval(payload)
                elif kind == "error":
                    self._append_log(f"错误  ·  {payload}", "error")
                    self.status_var.set("失败 · 可重试")
                    self.inspector_vars["runtime"].set("状态  ·  失败")
                    self.retry_button.configure(state=tk.NORMAL)
                elif kind == "done":
                    self._running = False
                    self.run_button.configure(state=tk.NORMAL)
                    self.stop_button.configure(state=tk.DISABLED)
                    self.inspector_vars["runtime"].set("状态  ·  就绪")
                    self.status_var.set("就绪 · Ctrl+Enter 发送")
                    if self._running:
                        self.retry_button.configure(state=tk.DISABLED)
                elif kind == "probe":
                    self.status_var.set(str(payload))
                    messagebox.showinfo("连接测试", str(payload), parent=self.root)
        except queue.Empty:
            pass
        self.root.after(100, self._poll_events)

    def _show_approval(self, approval: _Approval) -> None:
        request = approval.request
        dialog = tk.Toplevel(self.root)
        dialog.title("需要审批")
        dialog.transient(self.root)
        dialog.grab_set()
        dialog.configure(bg=self.colors["panel"])
        ttk.Label(dialog, text=f"{request.kind.value.upper()} 操作", style="Title.TLabel").pack(
            anchor="w", padx=18, pady=(18, 8)
        )
        ttk.Label(
            dialog,
            text=f"目标 / 命令\n{request.target}\n\n原因\n{request.reason or 'Agent 请求此操作'}",
            wraplength=560,
        ).pack(anchor="w", padx=18)
        buttons = ttk.Frame(dialog)
        buttons.pack(fill="x", padx=18, pady=18)

        def finish(approved: bool, session: bool = False) -> None:
            approval.approved = approved
            approval.session_allowed = session
            approval.completed.set()
            dialog.destroy()
            self._append_log(
                f"审批  ·  {'允许' if approved else '拒绝'}  ·  {request.kind.value}", "approval"
            )

        ttk.Button(buttons, text="拒绝", command=lambda: finish(False)).pack(side="right")
        ttk.Button(buttons, text="本会话允许", command=lambda: finish(True, True)).pack(
            side="right", padx=8
        )
        ttk.Button(
            buttons, text="允许一次", style="Accent.TButton", command=lambda: finish(True)
        ).pack(side="right")

    def _render_event(self, event: RuntimeEvent) -> None:
        if event.type is EventType.PROGRESS:
            self._append_log(event.content, "system")
        elif event.type is EventType.TOOL_CALL and event.tool_call:
            self.tool_timeline.insert(tk.END, f"调用  ·  {event.tool_call.name}")
            self._append_log(
                f"工具调用  ·  {event.tool_call.name}\n{event.tool_call.arguments}", "tool"
            )
        elif event.type is EventType.TOOL_RESULT and event.tool_result:
            self.tool_timeline.insert(
                tk.END, f"结果  ·  {event.tool_result.status.value}  ·  {event.tool_result.summary}"
            )
            self._append_log(f"工具结果  ·  {event.tool_result.summary}", "tool")
        elif event.type is EventType.FINAL:
            self._append_log(f"Agent  ·  {event.content}", "agent")
            usage = event.metadata.get("usage") or {}
            self.inspector_vars["tokens"].set(
                f"Token  ·  {usage.get('prompt_tokens', 0) + usage.get('completion_tokens', 0)}"
            )
            cache = event.metadata.get("cache") or {}
            self.inspector_vars["cache"].set(
                f"缓存  ·  {cache.get('hit_tokens', cache.get('cached_tokens', 0))} tokens"
            )
        elif event.type is EventType.ERROR:
            self._append_log(event.content, "error")
            self.status_var.set("失败 · 可重试")

    def _append_log(self, text: str, tag: str = "system") -> None:
        self.transcript.configure(state=tk.NORMAL)
        self.transcript.insert(tk.END, text + "\n\n", tag)
        self.transcript.see(tk.END)
        self.transcript.configure(state=tk.DISABLED)

    def _open_settings(self) -> None:
        dialog = tk.Toplevel(self.root)
        dialog.title("MiniCode-Py 设置")
        dialog.geometry("540x480")
        dialog.transient(self.root)
        frame = ttk.Frame(dialog, padding=20)
        frame.pack(fill="both", expand=True)
        frame.columnconfigure(1, weight=1)
        fields = (
            ("Provider", self.provider_var),
            ("Base URL", self.base_url_var),
            ("Model", self.model_var),
            ("Profile", self.profile_var),
        )
        for row, (label, var) in enumerate(fields):
            ttk.Label(frame, text=label).grid(row=row, column=0, sticky="w", pady=7)
            entry = ttk.Entry(frame, textvariable=var)
            entry.grid(row=row, column=1, sticky="ew", padx=(14, 0), pady=7)
        combo = ttk.Combobox(
            frame, textvariable=self.provider_var, values=list(self.PROVIDERS), state="readonly"
        )
        combo.grid(row=0, column=1, sticky="ew", padx=(14, 0), pady=7)
        combo.bind("<<ComboboxSelected>>", lambda _e: self._apply_provider_defaults(force=True))
        ttk.Label(frame, text="权限模式").grid(row=4, column=0, sticky="w", pady=7)
        ttk.Combobox(
            frame,
            textvariable=self.permission_var,
            values=("default", "plan", "auto"),
            state="readonly",
        ).grid(row=4, column=1, sticky="ew", padx=(14, 0), pady=7)
        ttk.Label(frame, text="API Key").grid(row=5, column=0, sticky="w", pady=7)
        key_entry = ttk.Entry(frame, textvariable=self.key_var, show="•")
        key_entry.grid(row=5, column=1, sticky="ew", padx=(14, 0), pady=7)
        ttk.Button(
            frame,
            text="显示 / 隐藏",
            command=lambda: key_entry.configure(show="" if key_entry.cget("show") else "•"),
        ).grid(row=5, column=2, padx=6)
        ttk.Label(frame, textvariable=self.key_status_var, style="Muted.TLabel").grid(
            row=6, column=1, sticky="w"
        )
        ttk.Label(
            frame,
            text="Key 仅保存在内存或 Windows Credential Manager, 不写入项目文件。",
            style="Muted.TLabel",
            wraplength=460,
        ).grid(row=7, column=0, columnspan=3, sticky="w", pady=(14, 18))
        buttons = ttk.Frame(frame)
        buttons.grid(row=8, column=0, columnspan=3, sticky="e")
        ttk.Button(buttons, text="测试连接", command=self._test_connection).pack(
            side="left", padx=4
        )
        ttk.Button(buttons, text="删除已保存 Key", command=self._delete_key).pack(
            side="left", padx=4
        )
        ttk.Button(buttons, text="仅本次使用", command=dialog.destroy).pack(side="left", padx=4)
        ttk.Button(
            buttons, text="安全保存到本机", style="Accent.TButton", command=self._save_key
        ).pack(side="left", padx=4)
        self._apply_provider_defaults()
        self._refresh_key_status()

    def _apply_provider_defaults(self, *, force: bool = False) -> None:
        _provider, url, model, _ = self.PROVIDERS[self.provider_var.get()]
        if force or not self.base_url_var.get().strip():
            self.base_url_var.set(url)
        if force or not self.model_var.get().strip():
            self.model_var.set(model)
        self._refresh_key_status()

    def _save_key(self) -> None:
        key = self.key_var.get().strip()
        provider, base_url, _model, _ = self._provider_values()
        if not key:
            messagebox.showwarning("未输入 Key", "请输入 API Key")
            return
        if not base_url:
            messagebox.showwarning("缺少 Base URL", "自定义 Provider 需要 Base URL")
            return
        try:
            self.credential_store.set(provider, base_url, key, self.profile_var.get())
            self._save_settings()
            self.key_var.set("")
            self._refresh_key_status()
            messagebox.showinfo("已保存", "API Key 已保存到系统凭据管理器")
        except CredentialStoreError as exc:
            messagebox.showerror("无法安全保存", f"{exc}\n将仅保留本次运行, 不会写入明文文件。")

    def _delete_key(self) -> None:
        provider, base_url, _model, _ = self._provider_values()
        try:
            self.credential_store.delete(provider, base_url, self.profile_var.get())
            self._refresh_key_status()
            messagebox.showinfo("已删除", "已删除该 Provider/profile 的保存凭据")
        except CredentialStoreError as exc:
            messagebox.showerror("删除失败", str(exc))

    def _test_connection(self) -> None:
        key, _ = self._resolve_key()
        if not key:
            messagebox.showwarning("未配置 Key", "请先输入或保存 API Key")
            return
        _provider, base_url, _model, _ = self._provider_values()
        self.status_var.set("正在测试连接…")

        def probe() -> None:
            async def run_probe() -> None:
                from openai import AsyncOpenAI

                client = AsyncOpenAI(api_key=key, base_url=base_url)
                await client.models.list()

            try:
                asyncio.run(run_probe())
                self._events.put(("probe", "连接成功"))
            except Exception as exc:
                self._events.put(("probe", f"连接失败 · {type(exc).__name__}"))

        threading.Thread(target=probe, daemon=True).start()

    def _new_session(self) -> None:
        self._append_log("已创建新会话", "system")

    def _restore_session(self) -> None:
        self._append_log("会话恢复 / 分叉将在选择后接入 SessionStore", "system")

    def _show_info(self) -> None:
        messagebox.showinfo("MiniCode-Py", "Memory、Skills 与会话数据由共享 Runtime 管理。")

    def _stop_task(self) -> None:
        if self._cancel_event is not None:
            self._cancel_event.set()
            self.status_var.set("正在停止…")

    def _retry_task(self) -> None:
        if self._last_task and not self._running:
            self.prompt.delete("1.0", tk.END)
            self.prompt.insert("1.0", self._last_task)
            self._start_task()

    def _copy_diagnostic(self) -> None:
        diagnostic = (
            f"status={self.status_var.get()}\n"
            f"provider={self.inspector_vars['provider'].get()}\n"
            f"model={self.inspector_vars['model'].get()}\n"
            f"runtime={self.inspector_vars['runtime'].get()}"
        )
        self.root.clipboard_clear()
        self.root.clipboard_append(diagnostic)
        self.status_var.set("诊断信息已复制 (不含 API Key)")

    def _on_close(self) -> None:
        self._stop_task()
        self.key_var.set("")
        self._save_settings()
        self.root.destroy()


def main() -> None:
    """Launch the desktop app using the current directory as workspace."""
    DesktopApp(Path.cwd()).run()


__all__ = ["DesktopApp", "RuntimeFactory", "main"]
