import type { KnowledgeHit } from "../knowledge/retrieval.js";

export function citationIds(answer: string) {
  return [...new Set([...answer.matchAll(/\[(KB-[A-Z]+-\d+)\]/g)].map(([, id]) => id))];
}

export function citedSources(answer: string, sources: KnowledgeHit[]) {
  return citationIds(answer).flatMap((id) => {
    const hit = sources.find((source) => source.id === id);
    if (!hit) return [];
    const title = hit.text.match(/^#\s+(.+)$/m)?.[1] ?? id;
    return [{ id, sourceId: hit.sourceId, source: hit.source, title, text: hit.text }];
  });
}
