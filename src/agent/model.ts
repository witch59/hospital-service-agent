import { ChatOpenAI } from "@langchain/openai";
import type { BaseChatModel } from "@langchain/core/language_models/chat_models";

export function createChatModel(maxRetries = 1, modelName?: string) {
  const apiKey = process.env.OPENAI_API_KEY?.trim();
  const model = modelName?.trim() || process.env.OPENAI_MODEL?.trim();
  const baseURL = process.env.OPENAI_BASE_URL?.trim();
  if (!apiKey || !model) throw new Error("请在 .env 中设置 OPENAI_API_KEY 和 OPENAI_MODEL");
  return new ChatOpenAI({
    apiKey,
    model,
    configuration: baseURL ? { baseURL } : undefined,
    timeout: 35_000,
    maxRetries,
  });
}

export function createRoutingModel(answerModel: BaseChatModel) {
  const model = process.env.OPENAI_ROUTING_MODEL?.trim();
  return model ? createChatModel(0, model) : answerModel;
}
