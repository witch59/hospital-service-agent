import { readFile } from "node:fs/promises";
import { join, resolve } from "node:path";
import { z } from "zod";
import { config, questionSchema } from "../src/config.js";
import { serviceIntent } from "../src/knowledge/documents.js";
import { closeMilvus } from "../src/knowledge/milvus.js";
import { retrieveKnowledge } from "../src/knowledge/retrieval.js";

const topK = 5;
const caseSchema = z.object({
  id: z.string().trim().min(1),
  query: questionSchema,
  expected_route: z.enum([...serviceIntent.options, "human_handoff", "out_of_scope"]),
  expected_doc_ids: z.array(z.string().regex(/^KB-[A-Z]+-\d+$/)),
});

async function runEvaluation(path: string) {
  const text = await readFile(path, "utf8");
  const cases = text.split(/\r?\n/).flatMap((line, index) => {
    if (!line.trim()) return [];
    try {
      const row = caseSchema.parse(JSON.parse(line.trim()));
      const route = serviceIntent.safeParse(row.expected_route);
      if (route.success !== (row.expected_doc_ids.length > 0)) {
        throw new Error("预期路由与预期文档列表不匹配");
      }
      return [{ ...row, serviceRoute: route.success ? route.data : undefined }];
    } catch (cause) {
      throw new Error(`${path} 第 ${index + 1} 行的评测样例无效`, { cause });
    }
  });

  const results = [];
  let totalMatches = 0;
  for (const row of cases) {
    if (!row.serviceRoute) continue;
    const hits = await retrieveKnowledge(row.query, row.serviceRoute, { topK }).catch((cause: unknown) => {
      throw new Error(`检索样例 ${row.id} 失败`, { cause });
    });
    const retrieved = hits.map(({ id }) => id);
    const expected = new Set(row.expected_doc_ids);
    const matches = new Set(retrieved.filter((id) => expected.has(id))).size;
    totalMatches += matches;
    results.push({
      id: row.id,
      route: row.serviceRoute,
      expected: row.expected_doc_ids.join(", "),
      retrieved: retrieved.join(", "),
      "P@5": matches / topK,
    });
  }
  if (!results.length) throw new Error("评测集没有可检索的样例");

  const meanPrecision = totalMatches / (results.length * topK);
  console.table(results);
  console.log("检索权重评测报告");
  console.log(`评测集 ${path}`);
  console.log(`生效权重  向量 ${config.vectorWeight}  关键词 ${config.keywordWeight}`);
  console.log(`样例总数 ${cases.length}  已评测 ${results.length}  跳过 ${cases.length - results.length}`);
  console.log(`平均 P@5 ${meanPrecision.toFixed(4)}`);
}

try {
  const path = resolve(process.argv[2] ?? join(config.knowledgeDir, "eval-cases.jsonl"));
  await runEvaluation(path);
} catch (error) {
  console.error(error);
  process.exitCode = 1;
} finally {
  closeMilvus();
}
