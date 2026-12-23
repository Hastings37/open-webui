# Turn routing and evidence previews

This branch extends Open WebUI at `0666e59d`. Build the server and web client from this checkout. A stock upstream container will not include these changes.

## 中文速览

普通聊天模型可作为统一入口。用户提问时，系统只取最近几条对话的文本来判断意图。查资料走只读路径，请求执行任务时保留用户可用的工具和原有审批流程。分类超时或输出不明确时，回退到只读问答。系统会在聊天状态中显示本轮选择。

文档插图独立建索引。先查正文，再在已命中且仍有权访问的文件里找图。正文与工具结果保持原样，点击预览时服务端重新校验文件权限。Ollama 返回异常向量时，可以开启分批隔离和片段恢复。下面三个开关可分别启用，均默认关闭。

## Try it

Set these in the **server process environment**. Use the IDs of registered chat models that the signed-in user can read. The examples below are placeholders.

```sh
export OWUI_ROUTER_ENTRY=assistant
export OWUI_ROUTER_CLASSIFIER=selector
export OWUI_ROUTER_READER=reader
export OWUI_ROUTER_COLLECTIONS=example-collection
export OWUI_FIGURE_CITATIONS=1
export OWUI_RECOVER_EMBEDDINGS=1
```

For a minimal setup set just `OWUI_ROUTER_ENTRY` and attach a plain text file. The classifier and reader then use the entry model. Restart the backend after changing the settings. Remove the entry variable to switch off routing. The other two features have independent switches.

1. Create a test document containing “Drafts expire after seven days”. Attach it and ask “When do drafts expire?” Expect **Knowledge** and a text citation if the model supports citations. Keep file context enabled on the reader.
2. Select a permitted read-only tool and ask “Use the calculator to add 24 and 18”. Expect **Tools**. Check the tool event and result. The entry model must support the selected tool. Routing decisions depend on the configured model.
3. Try a follow-up and a continued answer. Saved answers reuse their route. A continuation with no saved route defaults to read-only. Test with two accounts to verify that restricted files remain inaccessible.
4. For figures, enable Docling with embedded images and JSON output, upload a new illustrated document with a numbered caption, then ask about that figure. Expand the preview beneath the answer. Disable the feature and verify that the preview URL stops serving image bytes.

## Execution boundaries

```mermaid
flowchart LR
  A[New chat turn] --> B[Bounded text classifier]
  B -->|READ or uncertain| C[Reader without tool discovery]
  B -->|ACT| D[Entry model and permitted tools]
  C --> E[Retrieve passages]
  D --> F[Existing approvals and tool loop]
  F -->|Knowledge search| E
  E --> G[Text evidence for generation]
  E -->|Figure question| H[Rank previews from readable files]
  H --> I[UI reference]
  I -->|On click| J[Recheck access and file version]
```

- [Dispatch](../backend/open_webui/utils/intent_router.py) runs inside the chat handler. Saved turns use the active conversation branch. The classifier sees at most six text turns and 4,096 content characters, with a five-second timeout. It receives no explicit file list, system messages from the conversation, tool schemas or image parts. Text may still contain sensitive information. Use only providers approved for the conversation, including for classification, embeddings and query generation.
- [Middleware](../backend/open_webui/utils/middleware.py) skips automatic tool registration and Skill activation on the read path. Optional comma-separated collection IDs supplement attachments under normal access checks. Keep the reader configured for file context. Tool calls, approval resumption, internal tasks and automation have their own execution paths. Use ordinary registered models for routing. Trusted server extensions and the underlying provider remain part of the trust boundary. Classification never grants permissions.
- An optional [thinking filter](../examples/agent-routing/thinking_filter.py) can be imported as a workspace Filter and enabled for providers supporting `chat_template_kwargs.enable_thinking`. Review the code and leave it disabled on incompatible models.
- [Figure retrieval](../backend/open_webui/retrieval/figure_index.py) extracts up to 24 distinct PNG/JPEG previews per file from the first 64 Docling pictures with captions or descriptions. For supported figure queries it ranks previews by figure number and cosine similarity over at most eight cited files. The UI gets up to three references. An independent local SQLite cache stores captions, vectors and thumbnails under `DATA_DIR`. Protect it like the source files. It is designed for a single host. Reprocess documents after changing embedding models or enabling previews. Text hits determine the candidate files, so an image-only question with no text hits may yield no preview. Older chat records may retain stale links. File deletion clears the cache through the file repository. Switching the feature off disables serving and leaves the cache on disk.
- [Ollama recovery](../backend/open_webui/retrieval/embedding_recovery.py) retries numerical failures only. Batch bisection isolates problematic inputs. A single bad passage gets whitespace/table cleanup, then bounded splitting and length-weighted pooling. Each original batch gets at most 32 calls including the first. Invalid shapes, exhaustion and unrelated failures propagate. Recovery can change rankings. Compare with a representative corpus before enabling it for a shared index.

## Offline checks

From the repository root, with Python, pytest, pytest-asyncio, Starlette and Pillow installed, run

```sh
python -m pytest -q test/test_agent_routing.py
```

The tests use synthetic documents, mock model calls and a temporary SQLite file. They cover read/action selection, access denial, branch isolation, timeout, continuation, embedding shape and recovery, preview ranking, revocation and cleanup. A deployment still needs a live check with its actual model, Docling service and file permissions.
