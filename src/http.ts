import type { IncomingMessage, ServerResponse } from "node:http";

export function sendJson(response: ServerResponse, status: number, body: object) {
  response.writeHead(status, { "Content-Type": "application/json; charset=utf-8", "Cache-Control": "no-store" });
  response.end(JSON.stringify(body));
}

export async function readJson(request: IncomingMessage, response: ServerResponse, maxBytes: number) {
  if (request.headers["content-type"]?.split(";")[0]?.trim().toLowerCase() !== "application/json") {
    sendJson(response, 415, { error: "请使用 JSON 提交请求。" });
    return;
  }

  const chunks: Buffer[] = [];
  let size = 0;
  for await (const chunk of request.iterator({ destroyOnReturn: false })) {
    size += chunk.length;
    if (size > maxBytes) {
      sendJson(response, 413, { error: "请求内容过长。" });
      request.resume();
      return;
    }
    chunks.push(chunk);
  }

  try {
    const body: unknown = JSON.parse(Buffer.concat(chunks).toString("utf8"));
    return { body };
  } catch {
    sendJson(response, 400, { error: "请求不是有效的 JSON。" });
  }
}
