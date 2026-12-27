import { loadServiceDocuments, type ServiceIntent } from "./documents.js";

const segmenter = new Intl.Segmenter("zh-CN", { granularity: "word" });
const stopWords = new Set(["我", "你", "请问", "想", "的", "了", "吗", "呢", "在", "上", "是", "怎么", "哪里"]);

function tokenize(text: string) {
  return Array.from(segmenter.segment(text.normalize("NFKC").toLowerCase()))
    .filter(({ isWordLike, segment }) => isWordLike && !stopWords.has(segment))
    .map(({ segment }) => segment);
}

type ServiceDocument = Awaited<ReturnType<typeof loadServiceDocuments>>[number];

function tokenizeDocument(document: ServiceDocument) {
  const { aliases, keywords } = document.metadata;
  const title = document.pageContent.match(/^#\s+(.+)$/m)?.[1] ?? "";
  const tokens = [title, ...aliases, ...keywords].flatMap(tokenize);
  const counts = new Map<string, number>();
  for (const token of tokens) counts.set(token, (counts.get(token) ?? 0) + 1);
  return { document, counts, length: tokens.length };
}

function buildIndex(entries: ReturnType<typeof tokenizeDocument>[]) {
  const averageLength = Math.max(1, entries.reduce((sum, entry) => sum + entry.length, 0) / entries.length);
  const k1 = 1.2;
  const b = 0.75;
  const postings = new Map<string, { document: ServiceDocument; factor: number }[]>();
  for (const { document, counts, length } of entries) {
    const lengthFactor = k1 * (1 - b + b * length / averageLength);
    for (const [term, frequency] of counts) {
      const list = postings.get(term) ?? [];
      list.push({ document, factor: frequency * (k1 + 1) / (frequency + lengthFactor) });
      postings.set(term, list);
    }
  }
  return { postings, size: entries.length };
}

async function loadIndexes() {
  const entries = (await loadServiceDocuments()).map(tokenizeDocument);
  return {
    all: buildIndex(entries),
    process_consultation: buildIndex(entries.filter(e => e.document.metadata.intent === "process_consultation")),
    wayfinding: buildIndex(entries.filter(e => e.document.metadata.intent === "wayfinding")),
  };
}

let indexes: ReturnType<typeof loadIndexes> | undefined;

export async function searchKeywords(query: string, limit: number, intent?: ServiceIntent) {
  const terms = [...new Set(tokenize(query))];
  if (!terms.length) return [];
  indexes ??= loadIndexes().catch(error => {
    indexes = undefined;
    throw error;
  });
  const { postings, size } = (await indexes)[intent ?? "all"];
  const scores = new Map<ServiceDocument, number>();
  for (const term of terms) {
    const list = postings.get(term);
    if (!list) continue;
    const idf = Math.log1p((size - list.length + 0.5) / (list.length + 0.5));
    for (const { document, factor } of list) {
      scores.set(document, (scores.get(document) ?? 0) + idf * factor);
    }
  }
  return [...scores].map(([document, score]) => {
    const { id, source, source_id } = document.metadata;
    return { id, text: document.pageContent, source, sourceId: source_id, score };
  })
    .sort((left, right) => right.score - left.score || left.id.localeCompare(right.id))
    .slice(0, limit);
}
