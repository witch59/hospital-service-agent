import { loadServiceDocuments, type ServiceIntent } from "./documents.js";

const segmenter = new Intl.Segmenter("zh-CN", { granularity: "word" });
const stopWords = new Set(["我", "你", "请问", "想", "的", "了", "吗", "呢", "在", "上", "是", "怎么", "哪里"]);

function tokenize(text: string) {
  return Array.from(segmenter.segment(text.normalize("NFKC").toLowerCase()))
    .filter(({ isWordLike, segment }) => isWordLike && !stopWords.has(segment))
    .map(({ segment }) => segment);
}

export async function searchKeywords(query: string, limit: number, intent?: ServiceIntent) {
  const terms = [...new Set(tokenize(query))];
  if (!terms.length) return [];

  const entries = (await loadServiceDocuments())
    .filter(({ metadata }) => !intent || metadata.intent === intent)
    .map((document) => {
      const { aliases, keywords } = document.metadata;
      const title = document.pageContent.match(/^#\s+(.+)$/m)?.[1] ?? "";
      const tokens = [title, ...aliases, ...keywords].flatMap(tokenize);
      const counts = new Map<string, number>();
      for (const token of tokens) counts.set(token, (counts.get(token) ?? 0) + 1);
      return { document, counts, length: tokens.length };
    });
  if (!entries.length) return [];

  // BM25 balances term frequency, document frequency and document length.
  const averageLength = Math.max(1, entries.reduce((sum, entry) => sum + entry.length, 0) / entries.length);
  const termWeights = terms.map((term) => {
    const frequency = entries.filter(({ counts }) => counts.has(term)).length;
    return { term, idf: Math.log1p((entries.length - frequency + 0.5) / (frequency + 0.5)) };
  });
  const k1 = 1.2;
  const b = 0.75;
  return entries.map(({ document, counts, length }) => {
    const lengthFactor = k1 * (1 - b + b * length / averageLength);
    const score = termWeights.reduce((sum, { term, idf }) => {
      const frequency = counts.get(term) ?? 0;
      return sum + idf * frequency * (k1 + 1) / (frequency + lengthFactor);
    }, 0);
    const { id, source, source_id } = document.metadata;
    return { id, text: document.pageContent, source, sourceId: source_id, score };
  }).filter(({ score }) => score > 0)
    .sort((left, right) => right.score - left.score || left.id.localeCompare(right.id))
    .slice(0, limit);
}
