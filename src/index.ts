import { createInterface } from "node:readline/promises";
import { stdin, stdout } from "node:process";
import { askQuestion } from "./agent/index.js";
import { config } from "./config.js";
import { closeMilvus } from "./knowledge/milvus.js";
import { retrieveKnowledge } from "./knowledge/retrieval.js";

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
  const { answer, sources } = await askQuestion(question);
  console.log(answer);
  for (const hit of sources) {
    if (answer.includes(`[${hit.id}]`)) console.log(`[${hit.id}] ${hit.source} · ${hit.sourceId}`);
  }
}

try {
  const args = process.argv.slice(2);
  const searchOnly = args[0] === "--search-only";
  const question = (searchOnly ? args.slice(1) : args).join(" ").trim();
  if (question) {
    await runQuestion(question, searchOnly);
  } else if (!searchOnly && stdin.isTTY) {
    const terminal = createInterface({ input: stdin, output: stdout });
    console.log("医院服务 Agent 已启动。输入 exit 退出。");
    try {
      while (true) {
        const query = (await terminal.question("\n问题> ")).trim();
        if (["exit", "quit"].includes(query.toLowerCase())) break;
        if (!query) continue;
        try {
          await runQuestion(query, false);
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
}
