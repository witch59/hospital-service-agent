import { once } from "node:events";
import { createInterface } from "node:readline/promises";
import { stdin, stdout } from "node:process";
import { randomUUID } from "node:crypto";
import { isTracingEnabled } from "langsmith";
import { RunTree } from "langsmith/run_trees";
import { runQuestion as ask, type QuestionInput } from "./agent/index.js";
import { citedSources } from "./agent/citations.js";
import { emptyConversation, type Conversation } from "./agent/conversation.js";
import { config } from "./config.js";
import { closeMilvus } from "./knowledge/milvus.js";
import { retrieveKnowledge } from "./knowledge/retrieval.js";

async function printAnswer(input: QuestionInput) {
  const traceId = isTracingEnabled() ? randomUUID() : undefined;
  let draft = "";
  const write = async (text: string) => {
    if (!stdout.write(text)) await once(stdout, "drain");
  };
  let result: Awaited<ReturnType<typeof ask>>;
  try {
    result = await ask(input, { traceId, onOutput: async (event) => {
      if (event.type === "reset") {
        draft = "";
        await write("\n\n正在重新生成回答…\n");
        return;
      }
      draft += event.text;
      await write(event.text);
    } });
  } catch (error) {
    if (draft) await write("\n");
    if (traceId) console.error(`LangSmith 追踪编号 ${traceId}`);
    throw error;
  }
  const { answer, sources } = result;
  const remaining = answer.startsWith(draft) ? answer.slice(draft.length) : `\n\n${answer}`;
  await write(`${remaining}\n`);
  for (const hit of citedSources(answer, sources)) {
    console.log(`\n[${hit.id}] ${hit.source} · ${hit.sourceId}\n${hit.text}`);
  }
  if (traceId) console.log(`LangSmith 追踪编号 ${traceId}`);
  return result;
}

async function runQuestion(question: string, searchOnly: boolean) {
  if (searchOnly) {
    const hits = await retrieveKnowledge(question);
    const scoreLabel = config.keywordWeight === 0 ? "余弦相似度"
      : config.vectorWeight === 0 ? "BM25 分数" : "加权 RRF 分数";
    if (!hits.length) console.log("未检索到相关医院服务文档。");
    for (const hit of hits) {
      console.log(`\n[${hit.id}] ${hit.source} · ${hit.sourceId} · ${scoreLabel} ${hit.score.toFixed(5)}\n${hit.text}`);
    }
    return;
  }
  await printAnswer({ question });
}

try {
  const args = process.argv.slice(2);
  const searchOnly = args[0] === "--search-only";
  const question = (searchOnly ? args.slice(1) : args).join(" ").trim();
  if (question) {
    await runQuestion(question, searchOnly);
  } else if (!searchOnly && stdin.isTTY) {
    const terminal = createInterface({ input: stdin, output: stdout });
    console.log("医院服务 Agent 已启动。输入 /new 开始新对话，输入 exit 退出。");
    let conversation: Conversation = emptyConversation;
    try {
      while (true) {
        const query = (await terminal.question("\n问题> ")).trim();
        if (["exit", "quit"].includes(query.toLowerCase())) break;
        if (!query) continue;
        if (query.toLowerCase() === "/new") {
          conversation = emptyConversation;
          console.log("已开始新对话。");
          continue;
        }
        try {
          const result = await printAnswer({ question: query, conversation });
          conversation = result.conversation ?? conversation;
        } catch (error) {
          console.error(error instanceof Error ? error.message : String(error));
        }
      }
    } finally {
      terminal.close();
    }
  } else {
    throw new Error('请提供问题，例如 pnpm dev "第一次来医院怎么预约挂号？"');
  }
} catch (error) {
  console.error(error instanceof Error ? error.message : String(error));
  process.exitCode = 1;
} finally {
  closeMilvus();
  if (isTracingEnabled()) await RunTree.getSharedClient().awaitPendingTraceBatches();
}
