import type { KnowledgeHit } from "../knowledge/retrieval.js";

export const noEvidenceAnswer = "知识库没有查到相关办事指引，请查看医院官方服务入口或向导诊台咨询。";

export function citationIds(answer: string) {
  return [...new Set([...answer.matchAll(/\[(KB-[A-Z]+-\d+)\]/g)].map(([, id]) => id))];
}

const missingCitation = "Agent 的服务回答缺少文档引用";
const unknownCitation = "Agent 引用了未检索到的文档";

export function isCitationError(message: string) {
  return message.includes(missingCitation) || message.includes(unknownCitation);
}

export function citationError(citedIds: readonly string[], retrievedIds: readonly string[]) {
  const unknown = citedIds.find(id => !retrievedIds.includes(id));
  if (unknown) return `${unknownCitation} [${unknown}]`;
  if (!citedIds.length) return missingCitation;
  return undefined;
}

export function citedSources(answer: string, sources: KnowledgeHit[]) {
  return citationIds(answer).flatMap((id) => {
    const hit = sources.find((source) => source.id === id);
    if (!hit) return [];
    const title = hit.text.match(/^#\s+(.+)$/m)?.[1] ?? id;
    return [{ id, sourceId: hit.sourceId, source: hit.source, title, text: hit.text }];
  });
}
