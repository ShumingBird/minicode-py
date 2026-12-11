# Desktop 版

MiniCode-Py 提供一个基于 Python Tkinter 的原生桌面客户端，复用同一套 `AgentRuntime`、工具注册表、权限系统和会话存储。

## 启动

在 PowerShell 中：

```powershell
cd path\to\MiniCode   # the checkout you cloned
$env:DEEPSEEK_API_KEY = "你的 DeepSeek API Key"
uv run minicode-py desktop --workspace .
```

也可以直接运行桌面入口：

```powershell
uv run minicode-py-desktop
```

窗口中可以选择工作区、Provider、模型、Profile 和 Coding Task。API Key 支持“仅本次使用”或“安全保存到本机”：Windows 默认写入 Credential Manager，项目目录、Session、日志和配置文件都不会保存明文 Key。没有 Key 时窗口仍可打开设置页，不会直接退出。

## 设计

- Tkinter 主线程只负责窗口和渲染，模型调用在后台线程中执行。
- 后台线程通过 `asyncio.run` 驱动异步 `AgentRuntime`，不阻塞窗口。
- 写文件、Shell 和网络操作通过队列发送到主线程，使用审批卡提供“允许一次 / 本会话允许 / 拒绝”，低空间时仍可回退到弹窗。
- Agent 事件通过同一个队列回到 UI，展示聊天时间线、工具调用、工具结果、审批和最终回复；右侧检查器显示模型、权限、Token 与缓存统计。
- 偏好设置保存在 `data_home()` 对应的用户数据目录 `desktop-settings.json`，只包含 Provider、Base URL、Model、Profile、主题和权限模式，不包含凭据。
- API Key 解析顺序为：本次 UI 输入 > Credential Manager > 环境变量。Credential Manager 不可用时只保留本次运行，禁止明文回退。
- `Ctrl+Enter` 发送任务，`Esc` 或“停止”取消当前 Runtime，关闭窗口时清空临时 Key。
- 桌面端不复制业务逻辑；CLI、TUI 和 Desktop 共享 Runtime，保证行为一致。

## 打包建议

当前版本是源码可运行的桌面版。若要交付给没有 Python 环境的 Windows 用户，可以在项目虚拟环境中使用 PyInstaller 生成 exe：

```powershell
uv add --dev pyinstaller
uv run pyinstaller --noconsole --name MiniCode-Py --onefile --collect-all minicode_py .venv\Scripts\minicode-py-desktop.exe
```

实际发布前仍应测试目标机器上的 Tk、API 配置、权限弹窗和工作区路径，并对生成的 exe 做杀毒和签名检查。
