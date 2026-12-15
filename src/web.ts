import { once } from "node:events";
import { readFile } from "node:fs/promises";
import { createServer, type IncomingMessage, type ServerResponse } from "node:http";
import { z } from "zod";
import { conversationSchema } from "./agent/conversation.js";
import { askInConversation, askQuestion } from "./agent/index.js";
import { questionSchema } from "./config.js";
import { closeMilvus } from "./knowledge/milvus.js";

const pageUrl = new URL("../public/index.html", import.meta.url);
const chatSchema = z.object({
  question: questionSchema,
  detail: z.enum(["brief", "detailed"]).optional(),
  conversation: conversationSchema.optional(),
});
const maxBodyBytes = 196_608;
const agentError = "医院服务助手暂时无法回答，请稍后重试。";

function sendJson(response: ServerResponse, status: number, body: object) {
  response.writeHead(status, { "Content-Type": "application/json; charset=utf-8", "Cache-Control": "no-store" });
  response.end(JSON.stringify(body));
}

async function chat(request: IncomingMessage, response: ServerResponse, streaming: boolean) {
  if (request.headers["content-type"]?.split(";")[0]?.trim().toLowerCase() !== "application/json") {
    sendJson(response, 415, { error: "请使用 JSON 提交问题。" });
    return;
  }

  const chunks: Buffer[] = [];
  let size = 0;
  for await (const chunk of request.iterator({ destroyOnReturn: false })) {
    size += chunk.length;
    if (size > maxBodyBytes) {
      sendJson(response, 413, { error: "请求内容过长。" });
      request.resume();
      return;
    }
    chunks.push(chunk);
  }

  let body: unknown;
  try {
    body = JSON.parse(Buffer.concat(chunks).toString("utf8"));
  } catch {
    sendJson(response, 400, { error: "请求不是有效的 JSON。" });
    return;
  }

  const input = chatSchema.safeParse(body);
  if (!input.success) {
    sendJson(response, 400, { error: input.error.issues[0]?.message ?? "请检查提交的问题。" });
    return;
  }

  const controller = new AbortController();
  const { signal } = controller;
  response.once("close", () => {
    if (!response.writableEnded) controller.abort();
  });
  if (response.destroyed) return;
  const sendEvent = async (event: object) => {
    signal.throwIfAborted();
    if (!response.write(`${JSON.stringify(event)}\n`)) {
      await once(response, "drain", { signal });
    }
  };

  try {
    if (streaming) {
      response.writeHead(200, {
        "Content-Type": "application/x-ndjson; charset=utf-8",
        "Cache-Control": "no-store, no-transform",
        "X-Accel-Buffering": "no",
      });
      response.flushHeaders();
    }
    const { question, detail, conversation } = input.data;
    const options = { detail, signal, onOutput: streaming ? sendEvent : undefined };
    const result = conversation
      ? await askInConversation(question, conversation, options)
      : { ...await askQuestion(question, options), conversation: undefined };
    signal.throwIfAborted();
    const { route, answer, sources, conversation: next } = result;
    const references = sources.filter(({ id }) => answer.includes(`[${id}]`));
    const payload = {
      route,
      answer,
      sources: references.map(({ id, sourceId }) => ({ id, sourceId })),
      conversation: next,
    };
    if (streaming) {
      response.end(`${JSON.stringify({ type: "done", ...payload })}\n`);
    } else {
      sendJson(response, 200, payload);
    }
  } catch (error) {
    if (signal.aborted || response.destroyed) return;
    console.error("Agent request failed", error instanceof Error ? error.message : error);
    if (response.headersSent) {
      response.end(`${JSON.stringify({ type: "error", error: agentError })}\n`);
    } else {
      sendJson(response, 502, { error: agentError });
    }
  }
}

const port = z.coerce.number().int().min(1).max(65535).parse(process.env.WEB_PORT || 3000);
const host = "127.0.0.1";
const server = createServer(async (request, response) => {
  const path = request.url?.split("?")[0];
  try {
    if (path === "/" && (request.method === "GET" || request.method === "HEAD")) {
      const page = await readFile(pageUrl);
      response.writeHead(200, {
        "Content-Type": "text/html; charset=utf-8",
        "Content-Length": page.length,
        "Cache-Control": "no-cache",
      });
      response.end(request.method === "HEAD" ? undefined : page);
    } else if (path === "/api/health" && request.method === "GET") {
      sendJson(response, 200, { agents: 1 });
    } else if ((path === "/api/chat" || path === "/api/chat/stream") && request.method === "POST") {
      await chat(request, response, path === "/api/chat/stream");
    } else {
      sendJson(response, 404, { error: "页面或接口不存在。" });
    }
  } catch (error) {
    if (!response.destroyed && !response.headersSent) sendJson(response, 400, { error: "无法读取请求。" });
    if (!response.destroyed) console.error("Web request failed", error);
  }
});

server.listen(port, host, () => console.log(`医院服务助手网页已启动 http://${host}:${port}`));
for (const signal of ["SIGINT", "SIGTERM"] as const) {
  process.once(signal, () => server.close(closeMilvus));
}
