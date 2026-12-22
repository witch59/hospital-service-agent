import { ChatOpenAI } from "@langchain/openai";

export function createChatModel(maxRetries = 1) {
  const apiKey = process.env.OPENAI_API_KEY?.trim();
  const model = process.env.OPENAI_MODEL?.trim();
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
