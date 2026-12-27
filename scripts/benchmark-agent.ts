import { readFile } from "node:fs/promises";
import { parseArgs } from "node:util";
import { z } from "zod";
import { emptyConversation } from "../src/agent/conversation.js";
import { citationIds } from "../src/agent/citations.js";
import { assessAnswer, type EvaluationCase } from "../src/agent/evaluation.js";
import { runQuestion } from "../src/agent/index.js";
import { createChatModel } from "../src/agent/model.js";
import { retrieveKnowledge } from "../src/knowledge/retrieval.js";
import { closeMilvus } from "../src/knowledge/milvus.js";
import { dataset, hash, read, save, type AgentRecord, type AgentRun } from "./benchmark.js";

const { values } = parseArgs({ options: {
  concurrency: { type: "string", default: "1" }, resume: { type: "boolean" },
  "retry-errors": { type: "boolean" }, rejudge: { type: "boolean" }, cases: { type: "string" },
} });
const concurrency = z.coerce.number().int().min(1).max(8).parse(values.concurrency);
const judge = createChatModel();
async function evaluate(row: EvaluationCase): Promise<AgentRecord> {
  const searches: AgentRecord["searches"] = [];
  const start = performance.now();
  let output: Awaited<ReturnType<typeof runQuestion>> | undefined;
  let error: string | undefined;
  try {
    output = await runQuestion({ question: row.query, conversation: emptyConversation }, {
      onOutput: () => {},
      retrieve: async (query, intent, options) => {
        const hits = await retrieveKnowledge(query, intent, options);
        searches.push({ query, intent, ids: hits.map(h => h.id) });
        return hits;
      },
    });
  } catch (e) {
    error = e instanceof Error ? e.message : "调用失败";
  }
  const end = performance.now();
  const assessment = await assessAnswer(row, output, judge, error);
  return { id: row.id, actual: output?.routingLabel, answer: output?.answer,
    retrieved: output?.sources.map(s => s.id) ?? [], cited: citationIds(output?.answer ?? ""),
    searches, elapsedMs: Math.round(end - start), judgeMs: Math.round(performance.now() - end), assessment };
}

async function main() {
  const { rows: allRows, meta, docs } = await dataset();
  const selected = values.cases ? new Set(values.cases.split(",")) : undefined;
  const rows = selected ? allRows.filter(row => selected.has(row.id)) : allRows;
  if (selected && rows.length !== selected.size) throw new Error("存在未知评测编号");
  const name = selected ? "agent-subset" : "agent";
  if (values.rejudge && (values.resume || values["retry-errors"])) throw new Error("--rejudge 需单独运行");
  const model = process.env.OPENAI_MODEL!.trim();
  const files = ["agent/prompts", "agent/routing", "agent/index", "agent/evaluation", "agent/tools",
    "agent/conversation", "agent/citations", "agent/model", "knowledge/retrieval", "knowledge/keywords",
    "knowledge/milvus"];
  const version = hash(await Promise.all(files.map(async file =>
    (await readFile(`src/${file}.ts`, "utf8")).replaceAll("\r\n", "\n"))));
  const info = { ...meta, model, router: process.env.OPENAI_ROUTING_MODEL?.trim() || model, concurrency, version,
    ...(selected ? { cases: rows.map(row => row.id) } : {}) };
  const run: AgentRun = values.resume || values["retry-errors"] || values.rejudge ? await read<AgentRun>(name)
    : { meta: info, started: new Date().toISOString(), records: [] };
  if (hash(run.meta) !== hash(info)) throw new Error("评测配置或代码变化，请重新运行并保持相同并发数");
  if (values.rejudge) {
    if (!run.finished) throw new Error("请先完成全量评测");
    for (const record of run.records) {
      if (record.assessment.verdict !== "review_required") continue;
      const row = rows.find(r => r.id === record.id)!;
      if (!record.answer || !record.actual) throw new Error("缺少原答案或路由");
      const sources = record.retrieved.map(id => {
        const doc = docs.find(d => d.metadata.id === id);
        if (!doc) throw new Error("找不到原文档 " + id);
        return { id, text: doc.pageContent, source: doc.metadata.source, sourceId: doc.metadata.source_id, score: 0 };
      });
      record.reviewAttempts = (record.reviewAttempts ?? (record.initialReview ? 1 : 0)) + 1;
      record.initialReview ??= { reason: record.assessment.reason, judgeMs: record.judgeMs };
      const start = performance.now();
      record.assessment = await assessAnswer(row, { route: record.actual, routingLabel: record.actual,
        answer: record.answer, sources }, judge);
      record.judgeMs += Math.round(performance.now() - start);
      console.log(record.id, record.assessment.verdict);
      await save(name, run);
    }
    return;
  }
  const completed = new Map(run.records.map(r => [r.id, r]));
  const queue = rows.filter(row => {
    const previous = completed.get(row.id);
    return !previous || (values["retry-errors"] && ["runtime_error", "review_required"].includes(previous.assessment.verdict));
  });
  delete run.finished;
  let saving = Promise.resolve();
  let consecutiveErrors = 0;
  async function worker() {
    while (queue.length && consecutiveErrors < 5) {
      const row = queue.shift()!;
      const record = await evaluate(row);
      completed.set(row.id, record);
      const { verdict } = record.assessment;
      consecutiveErrors = verdict === "runtime_error" ? consecutiveErrors + 1 : 0;
      console.log(`${completed.size}/${rows.length} ${row.id} ${verdict} ${record.elapsedMs}ms`);
      saving = saving.then(async () => {
        run.records = rows.flatMap(r => completed.get(r.id) ?? []);
        await save(name, run);
      });
      await saving;
    }
  }
  await Promise.all(Array.from({ length: concurrency }, worker));
  if (queue.length) throw new Error("运行错误过多，已保留进度，排查后使用 --retry-errors");
  run.finished = new Date().toISOString();
  await save(name, run);
  console.log(`完成 ${run.records.length} 条，其中 ${run.records.filter(r => r.assessment.verdict === "passed").length} 条通过`);
}
try { await main(); } finally { closeMilvus(); }
