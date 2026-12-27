import type { EvaluationCase } from "../src/agent/evaluation.js";
import type { Meta } from "./benchmark.js";

export type Ranking = { id: string; gold: string[]; rankings: Record<string, string[]> };
export type RetrievalSet = { meta: Meta; size: number; records: Ranking[] };
export type RetrievalRun = {
  started: string; finished: string; dev: RetrievalSet; test: RetrievalSet; selected: number;
};

export function retrievalScores(records: Ranking[], key: string, k: number) {
  let first = 0, any = 0, all = 0, found = 0, total = 0, rr = 0;
  if (!records.length || k < 1) throw new Error("缺少检索样例或 K 无效");
  for (const { gold, rankings } of records) {
    const ranked = rankings[key].slice(0, k);
    const matches = gold.filter(id => ranked.includes(id)).length;
    const rank = ranked.findIndex(id => gold.includes(id)) + 1;
    first += Number(rank === 1);
    any += Number(matches > 0);
    all += Number(matches === gold.length);
    found += matches;
    total += gold.length;
    if (rank) rr += 1 / rank;
  }
  return { n: records.length, first, any, all, found, total, mrr: rr / records.length };
}

export function selectWeight(records: Ranking[], weights: number[], k: number) {
  return weights.map(weight => ({ weight, ...retrievalScores(records, String(weight), k) }))
    .sort((a, b) => b.all - a.all || b.mrr - a.mrr || b.first - a.first || b.weight - a.weight)[0].weight;
}

export function serviceCases(rows: EvaluationCase[]) {
  return rows.filter(row => row.expected_doc_ids.length > 0);
}

export function percentile(values: number[], p: number) {
  if (!values.length) throw new Error("缺少样本");
  return [...values].sort((a, b) => a - b)[Math.ceil(p * values.length) - 1];
}
