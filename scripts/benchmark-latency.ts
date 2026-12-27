import { closeMilvus } from "../src/knowledge/milvus.js";
import { searchKeywords } from "../src/knowledge/keywords.js";
import { retrieveKnowledge } from "../src/knowledge/retrieval.js";
import { serviceIntent } from "../src/knowledge/documents.js";
import { dataset, save } from "./benchmark.js";
import { percentile, serviceCases } from "./metrics.js";

try {
  const { rows, meta } = await dataset();
  const cases = serviceCases(rows);
  const warmup = cases[0];
  if (!warmup) throw new Error("缺少检索样例");
  await retrieveKnowledge(warmup.query, serviceIntent.parse(warmup.expected_route));

  const records: { id: string; bmMs: number; hybridMs: number; bm: [string, number][]; hybrid: [string, number][] }[] = [];
  for (const row of cases) {
    const intent = serviceIntent.parse(row.expected_route);
    const start = performance.now();
    const bm = await searchKeywords(row.query, 20, intent);
    const middle = performance.now();
    const hybrid = await retrieveKnowledge(row.query, intent);
    const end = performance.now();
    records.push({
      id: row.id, bmMs: middle - start, hybridMs: end - middle,
      bm: bm.map(hit => [hit.id, hit.score]), hybrid: hybrid.map(hit => [hit.id, hit.score]),
    });
  }
  await save("latency", { meta, records });
  console.table((["bmMs", "hybridMs"] as const).map(key => {
    const times = records.map(record => record[key]);
    return { method: key, count: times.length, p50: percentile(times, .5), p95: percentile(times, .95) };
  }));
} finally {
  closeMilvus();
}
