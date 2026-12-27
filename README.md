# 医院服务 Agent

使用 Node.js 24、pnpm、TypeScript 和 LangChain，提供就医流程与院内导引问答。检索结合 Milvus 向量召回和 BM25 关键词召回，聊天模型根据检索结果回答并引用医院知识库编号。

## 评测结果与复现

院内导引与检索性能优化后，25 道导引题通过 24 道。复测范围和耗时对照见[优化报告](reports/optimization.md)。下方全量报告记录优化前的基线。

[检索消融实验](reports/retrieval.md)比较 BM25、向量、加权 RRF、意图过滤和截断深度。[端到端报告](reports/agent.md)记录真实模型的路由、召回、引用、证据核对和耗时。回归集中的服务问答和直接回复采用不同判定规则。典型失败案例和改进建议见[评测解读](reports/README.md)。

完成下方入库步骤后，在根目录执行以下命令。本次报告采用 `RAG_TOP_K=5`、`RAG_MIN_SCORE=0.45`、向量与关键词权重 0.7 / 0.3。未设置时程序默认 K 为 4。

```powershell
pnpm.cmd eval:retrieval
pnpm.cmd eval:agent
pnpm.cmd eval:agent --rejudge
pnpm.cmd eval:report
```

- `eval:retrieval` 先在 100 条开发题的服务子集上做权重扫描，再用 151 条回归题的服务子集比较排序。检索实验无需聊天模型。只生成检索报告可用 `pnpm.cmd eval:report --retrieval-only`。
- `pnpm.cmd eval:latency` 在预热后对 91 道服务题逐题测量 BM25 和完整检索的耗时，输出毫秒分位数并保存本地 `latency.json`。使用项目配置的检索权重和标注意图。
- `pnpm.cmd eval:agent --cases test-18,test-103` 可单独复测指定题目，结果保存在本地 `agent-subset.json`。续跑或补核时传入相同的 `--cases` 列表。全量评测使用独立的 `agent.json`。
- `eval:agent` 默认串行，逐题调用配置的聊天服务，发送演示问句及必要的检索证据，会产生模型用量。无需 LangSmith 账号。如已配置追踪，请按需要关闭 `LANGSMITH_TRACING` 和 `LANGCHAIN_TRACING_V2`。证据核对由同一模型发起独立请求。现有 `agent:eval` 仍用于 LangSmith Experiments。
- 每次新运行会覆盖对应的本地记录。意外中断后用 `pnpm.cmd eval:agent --resume` 跳过已完成题。续跑时请保持模型、代码、数据和并发配置不变。不要同时启动两个端到端评测进程。
- `--rejudge` 每次只补核仍无有效判定的原答案。若持续限流，稍后可再次运行。它保留首次判定，不重跑生成，也不重评已有有效判定的题。另有 `--retry-errors` 供排障时使用，会重跑运行失败、待复核及未完成题，可能产生新的答案。
- 原始问答与模型评语保存在已忽略的 `data/evaluations/benchmark/`。报告命令检查配置、语料和题目完整性，在 `reports/` 生成 Markdown 和逐题 JSONL。命令成功仅表示评测完成，具体质量见报告。仅使用演示数据，勿将真实患者信息写入公开报告。

## 启动

在项目根目录使用 PowerShell。启动 Docker Desktop 和 Ollama 服务后执行以下命令。项目读取根目录已有的 `.env`，可参考 `.env.example` 查看配置项。

```powershell
pnpm.cmd install --frozen-lockfile
.\milvus\manage.ps1 start
ollama pull qwen3-embedding:0.6b
pnpm.cmd milvus:check
pnpm.cmd rag:ingest
```

Ollama 模型下载和医院文档入库已在当前主机完成。更新 Markdown 内容后运行 `pnpm.cmd rag:ingest`，它按文档编号更新记录并回读校验。入库后重启问答进程，让内存中的 BM25 索引读取最新资料。删除文档或更换向量模型时，可设置一个新的 `HOSPITAL_COLLECTION_NAME`，再重新入库。

## 查询

```powershell
pnpm.cmd rag:search "第一次来医院怎么预约挂号？"
pnpm.cmd dev "门诊药房在哪里？"
pnpm.cmd dev
```

`rag:search` 运行本地知识库检索。问答模式读取 `OPENAI_API_KEY`、`OPENAI_MODEL` 和可选的 `OPENAI_BASE_URL`，模型需支持工具调用。可选设置 OPENAI_ROUTING_MODEL，使用同一接口支持的低延迟模型完成意图路由和问题改写。问答模式会将问题发给配置的聊天服务，服务咨询和院内导引还会发送用于回答的检索片段。交互模式输入 `/new` 开始新对话，输入 `exit` 退出。

问答先判断问题属于流程咨询、院内导引、转人工还是超出服务范围。服务类问题按意图检索；多轮问题同时询问流程和地点时并行查两类资料，证据不足时最多补充一次检索。结果使用 `[KB-REG-001]` 一类的文档编号引用。转人工分支提供联系院方工作人员的指引。

命令行交互模式和网页保存最多 24 轮近期上下文，问答正文合计不超过 24,000 字符。意图路由通常使用最近 4 轮、会话摘要、当前服务事项和就医阶段，旧会话缺少摘要时先补建摘要。答案生成使用改写后的问题、会话摘要和上一轮问答。可先问「第一次来医院怎么预约挂号？」再问「那第二次来呢？」。如果追问可能指向多个步骤，助手会先请用户确认。

## 网页聊天

在项目根目录运行 `pnpm.cmd web`，然后打开 [http://127.0.0.1:3000](http://127.0.0.1:3000)。可在 `.env` 中通过 `WEB_PORT` 调整端口。网页复用命令行问答的模型和知识库配置。

网页左侧列出已开启的会话。选择一条即可查看完整问答和引用，并在原会话中继续追问。「新对话」会使用独立上下文。完整记录保存在当前浏览器，可在刷新后继续使用。窄屏可用导航栏里的「会话列表」按钮打开侧栏。

网页和命令行会在生成正文时逐步显示。网页可点「停止回答」，再用原有上下文重新查询。用户在当前会话说过「现在是一点」，之后可询问「现在几点？」来回顾该条信息。

`POST /api/chat/stream` 返回逐行 JSON。`delta` 附加正文，`reset` 清空临时正文，`done` 提供最终回答、引用及会话状态，`error` 结束失败的生成。`POST /api/chat` 可一次性获取完整 JSON。两个接口都可传 `conversation: {}` 启用多轮模式，后续请求带上上一轮完成时返回的 `conversation`。

页面位于 `public/index.html`，内置玻璃球静帧和 4 秒循环视频。如已将视频部署到 CDN，可将页面中 `orb-video` 元标签的 `content` 设置为视频地址。加载失败时页面会使用内置视频，开启「减少动态效果」时只显示静帧。

## 答案引用与 LangSmith 可观测性

网页中的引用卡片可展开查看文档标题、来源编号、文件路径及回答当时提供给模型的原文。命令行也会输出引用原文。引用正文使用该次召回的快照，知识库更新后仍可以核对历史回答。

服务回答至少要引用一篇本轮检索到的文档，补充检索的结果也可引用。漏引或引用未召回的编号会触发重试，流式输出会清除失败草稿。澄清、直接回复和固定的资料不足提示可以省略引用。在线校验检查文档编号，评测时再核对回答内容是否有原文支持。

在 `.env` 中设置 `LANGSMITH_TRACING=true`、`LANGSMITH_API_KEY`（可选 `LANGSMITH_PROJECT`），启动后在 LangSmith 的 Tracing Projects 查看问答链路。每次聊天的追踪编号由 `X-Trace-Id` 响应头与 `done` / `error` 事件中的 `traceId` 提供，网页和命令行均显示该编号。

追踪树以 `hospital_service_agent` 为入口，包含意图路由、问题改写、`hybrid_retrieval`、答案生成及引用校验。混合检索下的 `milvus_vector_search`、`bm25_keyword_search` 和 `weighted_rrf_fusion` 分别展示召回文档、分数、权重及耗时。通过 Trace ID 定位错误请求，可在 LangSmith 中查看对应执行记录，将失败问句加入评测集后重新运行实验。追踪启用时，咨询内容与召回资料会发送给配置的 LangSmith 服务。

端到端评测默认读取独立的 151 条测试问句，使用实际意图路由、混合检索、流式生成以及引用核对流程。测试集覆盖全部 58 篇可检索文档，其中流程咨询 66 条、院内导引 25 条、转人工 30 条、超范围 30 条（含 10 条急诊引导）。边界场景包括相近意图、混合请求、多文档检索、口语和缩写、输入中的指令干扰等。

```powershell
pnpm.cmd agent:eval
pnpm.cmd agent:eval --case test-01,test-36
pnpm.cmd agent:eval --file knowledge_base/eval-cases.jsonl --no-judge
```

评测命令首次运行时，将 JSONL 样例导入 LangSmith Dataset。数据集名称包含样例内容哈希，重复运行会复用同一版本。LangSmith Experiments 中保存评分、实际输出和链路，可比较多次评测结果。`end_to_end_pass` 为通过指标，`failure_type` 为以下判定。

| 判定 | 含义 |
| --- | --- |
| `passed` | 路由正确，服务问答的预期文档均召回并引用，且模型核对为有依据 |
| `routing_error` | 路由与标注不符 |
| `retrieval_miss` | 未召回全部预期文档 |
| `citation_error` | 服务回答缺少引用、遗漏预期文档或包含未召回的编号 |
| `unsupported_answer` | 证据核对模型发现回答缺乏引用依据或没有解决问题 |
| `runtime_error` | 请求执行过程中发生错误 |
| `review_required` | 关闭模型证据核对、核对失败或结论与列出的无依据主张冲突，需人工核对 |

证据核对使用当前配置的聊天模型，检查回答与本轮引用的原文并记录判定理由，可结合来源卡片复审。转人工、超范围样例按路由判定，急救样例独立核对急救标签。存在未通过或待人工核对的样例时，命令返回非零退出码。

## 人工工单

启动 `pnpm.cmd web` 后，可用「钱扣了但订单还显示待缴费，怎么办？」演示。Agent 给出转人工指引后，点「提交人工工单」，编辑问题说明并确认。页面会显示工单号，之后可在原回复下点「查看人工工单」，或通过顶部的「查工单」输入工单号。

客服在 `/staff` 打开工作台，输入启动终端显示的访问口令，填写接单人并接单。填写给用户的处理结果后点「标记已完成」。用户重新查询即可看到最新状态和结果。

工单状态依次为「待接单」「处理中」「已完成」。同一条转人工回复的重复提交复用工单号。客服并发接单时，只有首次成功的接单会写入接单人。SQLite 默认保存在 `data/tickets.sqlite`，重启后仍可查询。可以在 `.env` 中设置 `TICKET_DB_PATH` 更换文件位置，设置 `TICKET_STAFF_TOKEN` 保留固定访问口令。使用随机口令时，每次启动都会生成新口令并显示在终端。

这套工单流程用于本机演示，客服共用一个访问口令。工单保存用户确认提交的问题说明和客服处理结果。

## 混合检索权重

在根目录的 `.env` 设置以下参数。改完重启问答进程即可生效。

```dotenv
RAG_VECTOR_WEIGHT=0.7
RAG_KEYWORD_WEIGHT=0.3
RAG_TOP_K=4
```

向量路使用 Ollama 和 Milvus，首次查询时加载集合，后续查询复用加载状态。关键词路在首次查询时对本地 Markdown 的标题、常见问法和关键词建立 BM25 倒排索引，按意图和全库分别统计词频。两路均启用时，程序按文档编号去重，并用加权倒数排名融合（RRF）合并名次。每项权重取值为 0 到 1，程序按总和归一化。权重为 0 时关闭对应检索，两项至少有一项大于 0。

`RAG_TOP_K` 控制返回条数上限，默认 4，允许 1 到 20。`RAG_MIN_SCORE` 默认 0.45，用于过滤向量候选的余弦相似度。调整这些参数可以直接使用现有向量集合。

## 目录

```text
src/
  index.ts       命令行入口
  config.ts      环境变量与默认值
  agent/         问答流程、分类、提示词和检索工具
  knowledge/     Markdown 加载、Ollama 向量、Milvus 连接与检索
scripts/         入库与 Milvus 健康检查
milvus/          Docker Compose 和 PowerShell 管理命令
knowledge_base/  服务文档、路由资料和评测问句
tests/           知识库载入与 Agent 路由测试
```

服务索引来源为 `knowledge_base/` 下的 `01` 至 `05` 目录，每篇 Markdown 对应一条向量记录。当前环境文件沿用示例项目的 `KNOWLEDGE_FILE=./knowledge.txt` 和 `COLLECTION_NAME=docs`。本项目将这两个旧值识别为示例配置，实际使用 `knowledge_base/` 和 `rag_test.hospital_service_docs`。可通过 `KNOWLEDGE_DIR` 和 `HOSPITAL_COLLECTION_NAME` 指定其他路径与集合。

本地 Milvus 复用 Compose 项目 `milvus`，服务地址为 `127.0.0.1:19530`，健康端口为 `127.0.0.1:9091`，数据保存在 Docker 命名卷中。`./milvus/manage.ps1 status` 查看容器状态，`./milvus/manage.ps1 stop` 停止共享的本地 Milvus 服务。

```powershell
pnpm.cmd typecheck
pnpm.cmd check
```
