import assert from "node:assert/strict";
import { test } from "node:test";
import { percentile, retrievalScores, selectWeight } from "../scripts/metrics.js";
import { fusion, type KnowledgeHit } from "../src/knowledge/retrieval.js";

test("多文档题部分命中只计 Hit，缺失也进入 MRR 分母", () => {
  const records = [
    { id: "a", gold: ["A", "B"], rankings: { mix: ["A", "C", "B"] } },
    { id: "b", gold: ["C"], rankings: { mix: ["A", "C"] } },
    { id: "c", gold: ["C"], rankings: { mix: [] } },
  ];
  assert.deepEqual(retrievalScores(records, "mix", 2),
    { n: 3, first: 1, any: 2, all: 1, found: 2, total: 4, mrr: 0.5 });
  assert.equal(retrievalScores(records, "mix", 3).all, 2);
  assert.equal(retrievalScores(records, "mix", 1).all, 0);
});

test("权重优先找全预期文档，同分时按预设顺序选定", () => {
  const records = [{ id: "a", gold: ["A", "B"], rankings: {
    "0": ["A"], "0.5": ["C", "A", "B"], "0.6": ["A", "B"], "0.7": ["A", "B"],
  } }];
  assert.equal(selectWeight(records, [0, 0.5], 3), 0.5);
  assert.equal(selectWeight(records, [0.5, 0.6, 0.7], 3), 0.7);
  assert.equal(percentile([12, 4, 6, 1], .5), 4);
  assert.equal(percentile([12, 4, 6, 1], .95), 12);
});

test("共享候选池的 RRF 按编号合并，并保持单路排序可复用", async () => {
  const hit = (id: string): KnowledgeHit => ({ id, source: "", sourceId: "", text: "", score: 1 });
  const vectors = ["A", "B"].map(hit);
  const keywords = ["C", "B"].map(hit);
  const result = await fusion({ vectors, keywords, vectorWeight: .7, keywordWeight: .3, topK: 2 });
  assert.deepEqual(result.map(r => r.id), ["B", "A"]);
  assert.ok(Math.abs(result[0].score - 1 / 62) < 1e-10);
  assert.equal(vectors[0].score, 1);
  assert.equal(keywords[1].score, 1);
});
