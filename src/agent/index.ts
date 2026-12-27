import { setTimeout as delay } from "node:timers/promises";
import { AIMessage, AIMessageChunk, HumanMessage, ToolMessage } from "@langchain/core/messages";
import type { BaseChatModel } from "@langchain/core/language_models/chat_models";
import { createAgent, createMiddleware } from "langchain";
import { traceable } from "langsmith/traceable";
import { config, questionSchema } from "../config.js";
import type { ServiceIntent } from "../knowledge/documents.js";
import { retrieveKnowledge, type KnowledgeHit } from "../knowledge/retrieval.js";
import { appendTurn, type Conversation } from "./conversation.js";
import { createChatModel, createRoutingModel } from "./model.js";
import { servicePrompt } from "./prompts.js";
import { routeConversation, routeQuestion, type Route, type RoutingLabel } from "./routing.js";
import { createKnowledgeTool, formatContext } from "./tools.js";
import { citationError, citationIds, noEvidenceAnswer } from "./citations.js";

type AgentOptions = {
  model?: BaseChatModel;
  retrieve?: typeof retrieveKnowledge;
  detail?: "brief" | "detailed";
  signal?: AbortSignal;
  onOutput?: (event: AnswerOutput) => void | Promise<void>;
  traceId?: string;
};

export type QuestionInput = {
  question: string;
  conversation?: Conversation;
  detail?: "brief" | "detailed";
};
export type AnswerOutput = { type: "delta"; text: string } | { type: "reset" };

const detailInstructions = {
  brief: "保留必要说明和引用，尽量简明地回答。",
  detailed: "在知识库支持的范围内分步骤说明办理流程，保留关键条件和引用。",
};

type Answer = { route: Route; answer: string; sources: KnowledgeHit[] };
type RoutedAnswer = Answer & { routingLabel: RoutingLabel | "conversation_context" };

const directAnswers = {
  human_handoff: "这件事需要医院工作人员协助。请通过医院公示的人工客服、导诊台或对应服务窗口联系，并按院方要求提供相关凭证。",
  out_of_scope: "我可以协助查询医院的办理流程和院内位置。涉及病情、报告解读、用药、检查安全或是否需要急诊的个人判断，请联系医疗专业人员。",
  // KB-OOS-005 急救联络指引
  emergency_guidance: "请立即联系当地急救服务，由专业人员评估是否需要急诊。在中国大陆可拨打 120。已在院内请立即向现场医护人员求助。",
};

const maxRetries = 3;

async function retryQuestion<T>(options: AgentOptions, attempt: (options: AgentOptions) => Promise<T>): Promise<T> {
  const output = options.onOutput;
  let hasDraft = false;
  const retrieved = new Map<string, Promise<KnowledgeHit[]>>();
  const runOptions: AgentOptions = {
    ...options,
    retrieve: (query, intent, settings) => {
      const key = JSON.stringify([query, intent, settings?.topK]);
      const cached = retrieved.get(key);
      if (cached) return cached;
      const result = (options.retrieve ?? retrieveKnowledge)(query, intent, settings).catch((error) => {
        retrieved.delete(key);
        throw error;
      });
      retrieved.set(key, result);
      return result;
    },
    onOutput: output ? async (event) => {
      hasDraft = event.type === "delta";
      await output(event);
    } : undefined,
  };

  for (let retries = 0; ; retries++) {
    options.signal?.throwIfAborted();
    try {
      const result = await attempt(runOptions);
      options.signal?.throwIfAborted();
      return result;
    } catch (error) {
      options.signal?.throwIfAborted();
      if (hasDraft) await runOptions.onOutput?.({ type: "reset" });
      if (retries === maxRetries || (error instanceof Error && error.name === "AbortError")) throw error;
      console.warn(`Agent 问答失败，准备第 ${retries + 1}/${maxRetries} 次重试`, options.traceId ?? "", error instanceof Error ? error.message : String(error));
      await delay(1000 * 2 ** retries, undefined, { signal: options.signal });
    }
  }
}

export async function askQuestion(question: string, options: AgentOptions = {}): Promise<RoutedAnswer> {
  const query = questionSchema.parse(question);
  // The whole question owns the retry budget, including errors during streaming.
  const model = options.model ?? createChatModel(0);
  const routingModel = options.model ?? createRoutingModel(model);
  let route: RoutingLabel | undefined;
  return retryQuestion(options, async (runOptions) => {
    route ??= await routeQuestion(query, routingModel, runOptions.signal);
    return { ...await answerQuestion(route, query, query, model, runOptions), routingLabel: route };
  });
}

export async function askInConversation(
  question: string,
  conversation: Conversation,
  options: AgentOptions = {},
): Promise<RoutedAnswer & { conversation: Conversation }> {
  const input = questionSchema.parse(question);
  const model = options.model ?? createChatModel(0);
  const routingModel = options.model ?? createRoutingModel(model);
  let decision: Awaited<ReturnType<typeof routeConversation>> | undefined;
  return retryQuestion(options, async (runOptions) => {
    decision ??= await routeConversation(input, conversation, routingModel, runOptions.signal);
    const { route, query, secondaryQuery, stage, topic, memory, contextAnswer } = decision;
    runOptions.signal?.throwIfAborted();
    const serviceQuery = route === "process_consultation" || route === "wayfinding" ? query : null;
    const next = { ...conversation, stage, topic: serviceQuery === null ? conversation.topic : topic };
    if (memory !== undefined) next.memory = memory;
    let result: Answer;
    if (route === "conversation_context") {
      if (!contextAnswer) throw new Error("聊天模型未返回上下文答复");
      result = { route, answer: contextAnswer, sources: [] };
    } else {
      const answerInput = JSON.stringify({ question: input, query: serviceQuery, conversation: {
        ...next, turns: next.turns.slice(-1),
      } });
      result = await answerQuestion(route, serviceQuery, answerInput, model, runOptions, secondaryQuery);
    }
    return { ...result, routingLabel: route, conversation: appendTurn(next, input, result.answer) };
  });
}

export function runQuestion(input: QuestionInput, options: AgentOptions = {}) {
  return traceable(async ({ question, conversation, detail }: QuestionInput) => {
    const runOptions = { ...options, detail };
    const result = conversation
      ? await askInConversation(question, conversation, runOptions)
      : { ...await askQuestion(question, runOptions), conversation: undefined };
    options.signal?.throwIfAborted();
    return result;
  }, {
    name: "hospital_service_agent",
    ...(options.traceId ? { id: options.traceId } : {}),
    metadata: {
      embeddingModel: config.embeddingModel, collection: config.collection, topK: config.topK,
      minScore: config.minScore, vectorWeight: config.vectorWeight, keywordWeight: config.keywordWeight,
    },
  })(input);
}

async function answerQuestion(
  route: RoutingLabel,
  query: string | null,
  answerInput: string,
  model: BaseChatModel,
  options: AgentOptions,
  secondaryQuery?: string | null,
): Promise<Answer> {
  if (route === "emergency_guidance") {
    return { route: "out_of_scope", answer: directAnswers[route], sources: [] };
  }
  if (route === "human_handoff" || route === "out_of_scope") {
    return { route, answer: directAnswers[route], sources: [] };
  }
  if (query === null) {
    return { route, answer: "请问您指的是哪项就医服务或哪个办理步骤？可以补充步骤名称或引用前面的说明。", sources: [] };
  }

  const sources = new Map<string, KnowledgeHit>();
  const search = async (searchQuery: string, intent?: ServiceIntent, topK?: number) => {
    options.signal?.throwIfAborted();
    const hits = await (options.retrieve ?? retrieveKnowledge)(searchQuery, intent, topK === undefined ? undefined : { topK });
    options.signal?.throwIfAborted();
    return hits;
  };
  const addSources = (hits: KnowledgeHit[]) => {
    const newHits = hits.filter((hit) => !sources.has(hit.id));
    for (const hit of newHits) sources.set(hit.id, hit);
    return newHits;
  };
  const otherIntent = route === "process_consultation" ? "wayfinding" : "process_consultation";
  const initialResults = await Promise.all([
    search(query, route),
    ...(secondaryQuery ? [search(secondaryQuery, otherIntent, Math.min(config.topK, 3))] : []),
  ]);
  for (const hits of initialResults) addSources(hits);
  const initialHits = [...sources.values()];
  if (!initialHits.length) {
    return { route, answer: noEvidenceAnswer, sources: [] };
  }

  let supplementalSearchUsed = false;
  const knowledgeTool = createKnowledgeTool(async (searchQuery, intent) => {
    if (supplementalSearchUsed) return [];
    supplementalSearchUsed = true;
    return addSources(await search(searchQuery, intent, Math.min(config.topK, 3)));
  });
  const systemPrompt = options.detail ? `${servicePrompt}\n${detailInstructions[options.detail]}` : servicePrompt;
  const callId = "initial_hospital_knowledge_search";
  const boundedSearch = createMiddleware({
    name: "BoundedKnowledgeSearch",
    wrapModelCall: (request, handler) => {
      const searched = request.messages.some((message) => ToolMessage.isInstance(message) && message.tool_call_id !== callId);
      return handler(searched ? { ...request, tools: [] } : request);
    },
  });
  const agent = createAgent({ model, tools: [knowledgeTool], systemPrompt, middleware: [boundedSearch] });
  const input = {
    messages: [
      new HumanMessage(answerInput),
      new AIMessage({ content: "", tool_calls: [{ id: callId, name: knowledgeTool.name, args: { query } }] }),
      new ToolMessage({ content: formatContext(initialHits), tool_call_id: callId }),
    ],
  };
  const runConfig = { recursionLimit: 12, signal: options.signal };
  const answer = await traceable(async () => {
    let last;
    if (options.onOutput) {
      const output = options.onOutput;
      const stream = await agent.stream(input, { ...runConfig, streamMode: ["messages", "values"] });
      let hasDraft = false;
      let callingTool = false;
      const resetDraft = async () => {
        if (!hasDraft) return;
        hasDraft = false;
        await output({ type: "reset" });
      };
      for await (const [mode, data] of stream) {
        options.signal?.throwIfAborted();
        if (mode === "values") {
          last = data.messages.at(-1);
          if (ToolMessage.isInstance(last)) callingTool = false;
          if (AIMessage.isInstance(last) && last.tool_calls?.length) {
            callingTool = true;
            await resetDraft();
          }
        } else {
          const [chunk] = data;
          if (!AIMessageChunk.isInstance(chunk)) continue;
          if (chunk.tool_call_chunks?.length || chunk.tool_calls?.length) {
            callingTool = true;
            await resetDraft();
          } else if (!callingTool && chunk.text) {
            hasDraft = true;
            await output({ type: "delta", text: chunk.text });
          }
        }
      }
    } else {
      last = (await agent.invoke(input, runConfig)).messages.at(-1);
    }
    if (!last || !AIMessage.isInstance(last) || last.tool_calls?.length || !last.text.trim()) {
      throw new Error("Agent 未返回最终答案");
    }
    return last.text;
  }, { name: "answer_generation" })();
  const citations = citationIds(answer);
  await traceable(async (input: { citedIds: string[]; retrievedIds: string[]; noEvidence: boolean }) => {
    if (input.noEvidence) return { valid: true };
    const error = citationError(input.citedIds, input.retrievedIds);
    if (error) throw new Error(error);
    return { valid: true };
  }, { name: "citation_validation" })({
    citedIds: citations, retrievedIds: [...sources.keys()], noEvidence: answer.trim() === noEvidenceAnswer,
  });
  const usesDemoLayout = citations.some(id => sources.get(id)?.sourceId === "demo-outpatient-directory-v1");
  if (usesDemoLayout && !/演示主院区（虚构）|虚构的演示主院区/.test(answer)) {
    const note = "\n\n以上地点和路线适用于演示主院区（虚构）。实际就诊请核对对应院区的官方导览。";
    await options.onOutput?.({ type: "delta", text: note });
    return { route, answer: answer + note, sources: [...sources.values()] };
  }
  return { route, answer, sources: [...sources.values()] };
}
