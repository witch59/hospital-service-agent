import { randomBytes, randomUUID } from "node:crypto";
import { once } from "node:events";
import { readFile } from "node:fs/promises";
import { createServer, type IncomingMessage, type ServerResponse } from "node:http";
import { resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { z } from "zod";
import { isTracingEnabled } from "langsmith";
import { RunTree } from "langsmith/run_trees";
import { conversationSchema } from "./agent/conversation.js";
import { runQuestion } from "./agent/index.js";
import { citedSources } from "./agent/citations.js";
import { questionSchema } from "./config.js";
import { readJson, sendJson } from "./http.js";
import { closeMilvus } from "./knowledge/milvus.js";
import { createTicketApi } from "./tickets/http.js";
import { TicketStore } from "./tickets/store.js";

const pageUrl = new URL("../public/index.html", import.meta.url);
const staffPageUrl = new URL("../public/staff.html", import.meta.url);
const chatSchema = z.object({
  question: questionSchema,
  detail: z.enum(["brief", "detailed"]).optional(),
  conversation: conversationSchema.optional(),
});
const maxBodyBytes = 196_608;
const agentError = "医院服务助手暂时无法回答，请稍后重试。";

async function chat(request: IncomingMessage, response: ServerResponse, streaming: boolean) {
  const json = await readJson(request, response, maxBodyBytes);
  if (!json) return;
  const input = chatSchema.safeParse(json.body);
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
  const traceId = isTracingEnabled() ? randomUUID() : undefined;
  if (traceId) response.setHeader("X-Trace-Id", traceId);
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
    const result = await runQuestion(input.data, { traceId, signal, onOutput: streaming ? sendEvent : undefined });
    signal.throwIfAborted();
    const { route, answer, sources, conversation: next } = result;
    const payload = {
      traceId,
      route,
      answer,
      sources: citedSources(answer, sources),
      conversation: next,
    };
    if (streaming) {
      response.end(`${JSON.stringify({ type: "done", ...payload })}\n`);
    } else {
      sendJson(response, 200, payload);
    }
  } catch (error) {
    if (signal.aborted || response.destroyed) return;
    console.error("Agent request failed", traceId, error instanceof Error ? error.message : String(error));
    if (response.headersSent) {
      response.end(`${JSON.stringify({ type: "error", error: agentError, traceId })}\n`);
    } else {
      sendJson(response, 502, { error: agentError, traceId });
    }
  }
}

const port = z.coerce.number().int().min(1).max(65535).parse(process.env.WEB_PORT || 3000);
const host = "127.0.0.1";
const configuredStaffToken = process.env.TICKET_STAFF_TOKEN?.trim();
const staffToken = configuredStaffToken || randomBytes(18).toString("base64url");
const projectRoot = fileURLToPath(new URL("../", import.meta.url));
const ticketStore = new TicketStore(resolve(projectRoot, process.env.TICKET_DB_PATH?.trim() || "data/tickets.sqlite"));
const ticketApi = createTicketApi(ticketStore, staffToken);

const server = createServer(async (request, response) => {
  const path = request.url?.split("?")[0] ?? "";
  try {
    if ((path === "/" || path === "/staff") && (request.method === "GET" || request.method === "HEAD")) {
      const page = await readFile(path === "/staff" ? staffPageUrl : pageUrl);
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
    } else if (path === "/api/tickets" || path === "/api/tickets/lookup" || path === "/api/staff/tickets" || path.startsWith("/api/staff/tickets/")) {
      await ticketApi(request, response, path);
    } else {
      sendJson(response, 404, { error: "页面或接口不存在。" });
    }
  } catch (error) {
    if (!response.destroyed && !response.headersSent) sendJson(response, 500, { error: "服务暂时不可用，请稍后重试。" });
    if (!response.destroyed) console.error("Web request failed", error);
  }
});

server.listen(port, host, () => {
  console.log(`医院服务助手网页已启动 http://${host}:${port}`);
  console.log(`客服工作台 http://${host}:${port}/staff`);
  if (!configuredStaffToken) console.log(`本次启动的客服访问口令：${staffToken}`);
});
for (const signal of ["SIGINT", "SIGTERM"] as const) {
  process.once(signal, () => server.close(async () => {
    ticketStore.close();
    closeMilvus();
    if (isTracingEnabled()) await RunTree.getSharedClient().awaitPendingTraceBatches();
  }));
}
