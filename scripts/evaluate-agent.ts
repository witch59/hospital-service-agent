import { createHash } from "node:crypto";
import { readFile } from "node:fs/promises";
import { basename, join, resolve } from "node:path";
import { parseArgs } from "node:util";
import { Client } from "langsmith";
import { evaluate } from "langsmith/evaluation";
import type { Run, Example } from "langsmith/schemas";
import { emptyConversation } from "../src/agent/conversation.js";
import { assessAnswer, caseSchema, type EvaluationCase } from "../src/agent/evaluation.js";
import { runQuestion } from "../src/agent/index.js";
import { createChatModel } from "../src/agent/model.js";
import { config } from "../src/config.js";
import { closeMilvus } from "../src/knowledge/milvus.js";

async function syncDataset(client: Client, name: string, rows: EvaluationCase[]) {
  const dataset = await client.hasDataset({ datasetName: name })
    ? await client.readDataset({ datasetName: name })
    : await client.createDataset(name, { description: "医院服务 Agent 端到端回归评测，来源为仓库 JSONL" });
  const existing = new Set<string>();
  for await (const example of client.listExamples({ datasetId: dataset.id })) {
    existing.add(String(example.inputs.id));
  }
  const missing = rows.filter(({ id }) => !existing.has(id));
  if (missing.length) {
    await client.createExamples(missing.map(({ id, query, ...reference }) => ({
      dataset_id: dataset.id,
      inputs: { id, query },
      outputs: reference,
    })));
  }
  return dataset;
}

async function main() {
  const { values } = parseArgs({
    options: { file: { type: "string" }, case: { type: "string", multiple: true }, "no-judge": { type: "boolean" } },
  });
  const path = resolve(values.file ?? join(config.knowledgeDir, "eval-test-cases.jsonl"));
  const content = await readFile(path, "utf8");
  const cases = content.split(/\r?\n/).filter((line) => line.trim()).map((line) => caseSchema.parse(JSON.parse(line)));
  const ids = new Set(cases.map(({ id }) => id));
  if (ids.size !== cases.length || !cases.length) throw new Error("评测集存在重复编号或为空");
  const selected = new Set(values.case?.flatMap((id) => id.split(",")) ?? ids);
  if (!selected.size || [...selected].some((id) => !ids.has(id))) throw new Error("存在无效的评测样例编号");

  const name = `hospital-service-${basename(path, ".jsonl")}-${createHash("sha256").update(JSON.stringify(cases)).digest("hex").slice(0, 10)}`;
  const client = new Client();
  const dataset = await syncDataset(client, name, cases);
  const examples = [];
  for await (const example of client.listExamples({ datasetId: dataset.id })) {
    if (selected.has(String(example.inputs.id))) examples.push(example);
  }
  if (examples.length !== selected.size) throw new Error("LangSmith 数据集样例数量与本地选择不一致");

  const judge = values["no-judge"] ? undefined : createChatModel();
  const result = await evaluate(
    async (input: { query: string }) => runQuestion({ question: input.query, conversation: emptyConversation }, { onOutput: () => {} }),
    {
      data: examples,
      client,
      experimentPrefix: "hospital-service-agent",
      maxConcurrency: 1,
      metadata: { vectorWeight: config.vectorWeight, keywordWeight: config.keywordWeight, topK: config.topK, minScore: config.minScore, judge: Boolean(judge) },
      evaluators: [async ({ run, inputs, outputs, referenceOutputs }: {
        run: Run; example: Example; inputs: Record<string, unknown>;
        outputs: Record<string, unknown>; referenceOutputs?: Record<string, unknown>;
      }) => {
        const row = caseSchema.parse({ ...inputs, ...referenceOutputs });
        const assessment = await assessAnswer(row, outputs?.route ? outputs as Awaited<ReturnType<typeof runQuestion>> : undefined, judge, run.error ?? undefined);
        return [
          { key: "end_to_end_pass", score: assessment.verdict === "passed" ? 1 : 0, comment: assessment.reason },
          { key: "failure_type", value: assessment.verdict, comment: assessment.reason },
        ];
      }],
    },
  );
  if (result.results.length !== selected.size) throw new Error("LangSmith 返回的评测结果数量不完整");
  for (const row of result.results) {
    const feedback = row.evaluationResults.results.find(({ key }) => key === "failure_type");
    console.log(`${row.example.inputs.id} ${feedback?.value ?? "review_required"} — ${feedback?.comment ?? row.run.error ?? ""}（${row.run.id}）`);
    if (feedback?.value !== "passed") process.exitCode = 1;
  }
  console.log(`LangSmith 数据集：${name}\n实验：${result.experimentName}`);
  await client.awaitPendingTraceBatches();
}

try {
  await main();
} catch (error) {
  console.error(error instanceof Error ? error.message : String(error));
  process.exitCode = 1;
} finally {
  closeMilvus();
}
