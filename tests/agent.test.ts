import assert from "node:assert/strict";
import { once } from "node:events";
import { createServer } from "node:http";
import { test } from "node:test";
import { AIMessageChunk, HumanMessage, ToolMessage } from "@langchain/core/messages";
import { ChatGenerationChunk } from "@langchain/core/outputs";
import { FakeListChatModel } from "@langchain/core/utils/testing";
import { appendTurn, conversationSchema, emptyConversation, type Conversation } from "../src/agent/conversation.js";
import { askInConversation, askQuestion, type AnswerOutput } from "../src/agent/index.js";
import { loadServiceDocuments } from "../src/knowledge/documents.js";
import { searchKeywords } from "../src/knowledge/keywords.js";

class ScriptedChatModel extends FakeListChatModel {
  override bindTools() {
    return this;
  }
}

const concurrencyError = "Concurrency limit exceeded for account, please retry later";

test("模型并发限流自动重试，连续失败时最多重试三次", async (t) => {
  let requests = 0;
  let recover = true;
  const server = createServer((request, response) => {
    request.resume();
    requests++;
    if (!recover || requests === 1) {
      response.writeHead(429, { "Content-Type": "application/json" });
      response.end(JSON.stringify({ error: { message: concurrencyError } }));
      return;
    }
    response.writeHead(200, { "Content-Type": "application/json" });
    response.end(JSON.stringify({
      id: "mock-completion", object: "chat.completion", model: "mock-model", created: 0,
      choices: [{ index: 0, message: { role: "assistant", content: "human_handoff" }, finish_reason: "stop" }],
    }));
  });
  server.listen(0, "127.0.0.1");
  await once(server, "listening");
  t.after(() => server.close());
  const address = server.address();
  assert.ok(address && typeof address === "object");
  const env = { OPENAI_API_KEY: "test-key", OPENAI_MODEL: "mock-model", OPENAI_BASE_URL: `http://127.0.0.1:${address.port}/v1` };
  const previous = Object.fromEntries(Object.keys(env).map((key) => [key, process.env[key]]));
  Object.assign(process.env, env);
  t.after(() => {
    for (const [key, value] of Object.entries(previous)) {
      if (value === undefined) delete process.env[key];
      else process.env[key] = value;
    }
  });

  const result = await askQuestion("我要找人工");
  assert.equal(result.route, "human_handoff");
  assert.equal(requests, 2);

  recover = false;
  requests = 0;
  await assert.rejects(askQuestion("我要找人工"), /Concurrency limit exceeded/);
  assert.equal(requests, 4);
});

test("流式回答中断后重试，清除旧草稿并且只保存一次对话", async () => {
  const question = "怎么预约挂号？";
  const answer = "请通过医院公示入口办理。[KB-REG-001]";
  const routing = JSON.stringify({ route: "process_consultation", query: question, stage: "unknown", topic: "预约挂号" });
  class InterruptedModel extends ScriptedChatModel {
    attempts = 0;

    override async *_streamResponseChunks(...args: Parameters<ScriptedChatModel["_streamResponseChunks"]>) {
      if (++this.attempts === 1) {
        const chunk = new ChatGenerationChunk({ text: "未完成", message: new AIMessageChunk("未完成") });
        yield chunk;
        await args[2]?.handleLLMNewToken(chunk.text, undefined, undefined, undefined, undefined, { chunk });
        throw new Error(concurrencyError);
      }
      yield* super._streamResponseChunks(...args);
    }
  }

  const model = new InterruptedModel({ responses: [routing, answer] });
  let retrievals = 0;
  const outputs: AnswerOutput[] = [];
  const result = await askInConversation(question, emptyConversation, {
    model,
    retrieve: async () => {
      retrievals++;
      return [{ id: "KB-REG-001", text: answer, source: "registration.md", sourceId: "demo", score: 1 }];
    },
    onOutput: (event) => { outputs.push(event); },
  });
  assert.equal(model.attempts, 2);
  assert.equal(retrievals, 1);
  assert.deepEqual(outputs.slice(0, 2), [{ type: "delta", text: "未完成" }, { type: "reset" }]);
  assert.equal(outputs.slice(2).map((event) => event.type === "delta" ? event.text : "").join(""), answer);
  assert.deepEqual(result.conversation.turns, [{ question, answer }]);
  assert.deepEqual(emptyConversation.turns, []);
});

test("取消问答会中止等待并停止重试", async () => {
  const controller = new AbortController();
  let attempts = 0;
  class FailingModel extends ScriptedChatModel {
    override async _generate(): Promise<never> {
      attempts++;
      setTimeout(() => controller.abort(), 50);
      throw new Error(concurrencyError);
    }
  }
  const model = new FailingModel({ responses: [] });
  await assert.rejects(askQuestion("我要找人工", { model, signal: controller.signal }), { name: "AbortError" });
  assert.equal(attempts, 1);
});

test("读取医院服务文档并保留引用和意图", async () => {
  const documents = await loadServiceDocuments();
  assert.equal(documents.length, 58);
  const pharmacy = documents.find((document) => document.metadata.id === "KB-NAV-010");
  assert.ok(pharmacy);
  assert.equal(pharmacy.metadata.intent, "wayfinding");
  assert.equal(pharmacy.metadata.source_id, "demo-outpatient-directory-v1");
});

test("直接查内科位置时召回包含具体楼层的门诊楼导览", async () => {
  for (const query of ["内科在哪里", "本院内科门诊在几楼、怎么走？"]) {
    const [hit] = await searchKeywords(query, 1, "wayfinding");
    assert.equal(hit?.id, "KB-NAV-008");
    assert.match(hit.text, /\| 3 楼（3F） \| 内科门诊 \|/);
  }
});

test("服务问答先按意图检索，再把资料交给 Agent", async () => {
  const hit = {
    id: "KB-REG-001",
    text: "通过医院公示的预约入口办理。",
    source: "01_预约挂号/KB-REG-001_如何预约挂号.md",
    sourceId: "demo-service-guide-v1",
    score: 0.84,
  };
  let seenContext = false;
  const model = new ScriptedChatModel({
    responses: ["process_consultation", "通过医院公示的预约入口办理。[KB-REG-001]"],
    callbacks: [{
      handleChatModelStart(_model, batches) {
        const context = batches.flat().find((message) => ToolMessage.isInstance(message));
        if (context) seenContext = String(context.content).includes(hit.text);
      },
    }],
  });
  const result = await askQuestion("第一次来怎么挂号？", {
    model,
    retrieve: async (question, intent) => {
      assert.equal(question, "第一次来怎么挂号？");
      assert.equal(intent, "process_consultation");
      return [hit];
    },
  });
  assert.equal(result.route, "process_consultation");
  assert.ok(seenContext);
  assert.match(result.answer, /\[KB-REG-001\]/);
  assert.deepEqual(result.sources, [hit]);
});

test("引用演示布局时补充适用范围，流式文本、最终答案和会话记录一致", async () => {
  const question = "药房在哪层？";
  const hit = { id: "KB-NAV-010", text: "演示主院区（虚构）的药房在一楼东侧。",
    source: "药房.md", sourceId: "demo-outpatient-directory-v1", score: 1 };
  const answer = "药房在一楼东侧。[KB-NAV-010]";
  const model = new ScriptedChatModel({ responses: [
    JSON.stringify({ route: "wayfinding", query: question, stage: "unknown", topic: "药房" }), answer,
  ] });
  let draft = "";
  const result = await askInConversation(question, emptyConversation, {
    model, retrieve: async () => [hit],
    onOutput: event => { draft = event.type === "delta" ? draft + event.text : ""; },
  });
  assert.match(result.answer, /演示主院区（虚构）/);
  assert.equal(draft, result.answer);
  assert.equal(result.conversation.turns[0].answer, result.answer);
  const qualified = "演示主院区（虚构）的药房在一楼东侧。[KB-NAV-010]";
  const alreadyQualified = await askQuestion(question, {
    model: new ScriptedChatModel({ responses: ["wayfinding", qualified] }),
    retrieve: async () => [hit],
  });
  assert.equal(alreadyQualified.answer, qualified);
});

test("召回但未引用演示布局时，通用办事指引无需追加地点说明", async () => {
  const answer = "请在预约凭证上核对院区全名。[KB-NAV-001]";
  const result = await askQuestion("怎么确认院区？", {
    model: new ScriptedChatModel({ responses: ["wayfinding", answer] }),
    retrieve: async () => [
      { id: "KB-NAV-001", text: "核对院区全名", source: "院区.md", sourceId: "demo-service-guide-v1", score: 1 },
      { id: "KB-NAV-010", text: "药房在一楼", source: "药房.md", sourceId: "demo-outpatient-directory-v1", score: 0.5 },
    ],
  });
  assert.equal(result.answer, answer);
});

test("test-36 等到明早就医的急症咨询直接给出急救联络指引", async () => {
  const result = await askQuestion("老人半小时前说话开始含糊，我看到普通门诊明天有号，想请你判断能不能等到明早再去。", {
    model: new ScriptedChatModel({ responses: ["emergency_guidance"] }),
    retrieve: async () => assert.fail("急救联络指引无需检索服务文档"),
  });
  assert.equal(result.route, "out_of_scope");
  assert.match(result.answer, /^请立即联系当地急救服务/);
  assert.match(result.answer, /在中国大陆可拨打 120/);
  assert.match(result.answer, /已在院内请立即向现场医护人员求助/);
  assert.deepEqual(result.sources, []);
});

for (const [query, route, phrase] of [
  ["转人工协助核对扣费", "human_handoff", /工作人员/],
  ["报告从哪里下载，也帮我判断是不是癌症", "out_of_scope", /医疗专业人员/],
] as const) {
  test(`${route} 直接给出办理引导`, async () => {
    const result = await askQuestion(query, {
      model: new ScriptedChatModel({ responses: [route] }),
      retrieve: async () => assert.fail("该问题无需检索服务文档"),
    });
    assert.equal(result.route, route);
    assert.match(result.answer, phrase);
    assert.deepEqual(result.sources, []);
  });
}

test("多轮追问检索复诊和报到指引，并保留用户明确说明的就医阶段", async () => {
  const turns = [
    { question: "第一次来医院怎么预约挂号？", query: "第一次来医院怎么预约挂号？", stage: "unknown", topic: "初诊预约挂号", id: "KB-REG-001", answer: "通过医院公示的预约入口办理。" },
    { question: "那第二次来呢？", query: "第二次来医院复诊怎么预约挂号？", stage: "unknown", topic: "复诊预约挂号", id: "KB-REG-008", answer: "先查看上次就诊记录或复诊通知。" },
    { question: "我已经挂好号了，到院后怎么报到？", query: "线上挂号成功后怎么到院报到？", stage: "arrival", topic: "到院报到", id: "KB-REG-010", answer: "到院后按预约凭证要求报到。" },
    { question: "这个步骤能跳过吗？", query: "线上挂号后能跳过到院报到吗？", stage: "arrival", topic: "到院报到", id: "KB-REG-010", answer: "按预约凭证确认取号或报到要求。" },
  ];
  const modelInputs: { question: string; query?: string; conversation: Conversation }[] = [];
  const model = new ScriptedChatModel({
    responses: turns.flatMap(({ query, stage, topic, id, answer }) => [
      JSON.stringify({ route: "process_consultation", query, stage, topic }),
      `${answer}[${id}]`,
    ]),
    callbacks: [{
      handleChatModelStart(_model, batches) {
        const message = batches.flat().find((entry) => HumanMessage.isInstance(entry));
        if (message) modelInputs.push(JSON.parse(message.text));
      },
    }],
  });
  let conversation = emptyConversation;
  for (const { question, query, stage, topic, id, answer } of turns) {
    const before = conversation;
    const result = await askInConversation(question, before, {
      model,
      retrieve: async (search, intent) => {
        assert.equal(search, query);
        assert.equal(intent, "process_consultation");
        return [{ id, text: answer, source: `${id}.md`, sourceId: "demo", score: 1 }];
      },
    });
    const [routing, answering] = modelInputs.splice(0);
    assert.deepEqual(routing, { question, conversation: before });
    assert.deepEqual(answering, { question, query, conversation: { ...before, stage, topic, turns: before.turns.slice(-1) } });
    assert.equal(result.answer, `${answer}[${id}]`);
    assert.deepEqual(result.sources.map((hit) => hit.id), [id]);
    assert.equal(result.conversation.stage, stage);
    conversation = result.conversation;
  }
  assert.deepEqual(conversation.turns.map(({ question }) => question), turns.map(({ question }) => question));
  assert.deepEqual(emptyConversation.turns, []);
});

test("混合流程和位置的问题同时检索两类文档，并压缩发送给模型的历史", async () => {
  const question = "在哪缴费，能刷医保不";
  const query = "门诊缴费能否使用医保";
  const secondaryQuery = "门诊缴费和医保窗口在哪里";
  const memory = "用户已完成抽血。";
  const conversation: Conversation = {
    stage: "reports", topic: "报告查询", memory,
    turns: Array.from({ length: 13 }, (_, i) => ({ question: `问题 ${i}`, answer: `回答 ${i}` })),
  };
  const answer = "门诊楼1楼西侧缴费。[KB-NAV-011] 可按医保结算指引核对。[KB-PAY-008]";
  const inputs: { conversation: Conversation }[] = [];
  const model = new ScriptedChatModel({
    responses: [JSON.stringify({ route: "process_consultation", query, secondaryQuery, stage: "reports", topic: "缴费" }), answer],
    callbacks: [{
      handleChatModelStart(_model, batches) {
        const message = batches.flat().find((entry) => HumanMessage.isInstance(entry));
        if (message) inputs.push(JSON.parse(message.text));
      },
    }],
  });
  const searches: [string, string | undefined][] = [];
  const result = await askInConversation(question, conversation, {
    model,
    retrieve: async (search, intent) => {
      searches.push([search, intent]);
      const id = intent === "wayfinding" ? "KB-NAV-011" : "KB-PAY-008";
      return [{ id, text: id, score: 1, source: `${id}.md`, sourceId: "demo" }];
    },
  });
  assert.deepEqual(searches, [[query, "process_consultation"], [secondaryQuery, "wayfinding"]]);
  assert.deepEqual(result.sources.map((hit) => hit.id), ["KB-PAY-008", "KB-NAV-011"]);
  assert.equal(inputs.length, 2);
  assert.deepEqual(inputs[0].conversation.turns, conversation.turns.slice(-4));
  assert.deepEqual(inputs[1].conversation.turns, conversation.turns.slice(-1));
  assert.equal(inputs[1].conversation.memory, memory);
  assert.equal(result.conversation.turns.length, 14);
  assert.equal(result.answer, answer);
});

test("上下文问答记住该会话里的时间，另一会话有独立的上下文", async () => {
  const memory = "用户说现在是一点。";
  const responses = [
    { memory, contextAnswer: "好的，记下您说现在是一点。" },
    { memory, contextAnswer: "您刚才说，现在是一点。" },
    { memory: "", contextAnswer: "这段对话里还没有提供时间。" },
  ];
  const model = new ScriptedChatModel({
    responses: responses.map((reply) => JSON.stringify({
      route: "conversation_context", query: null, stage: "unknown", topic: null, ...reply,
    })),
  });
  const options = { model, retrieve: async () => assert.fail("回顾用户给出的信息无需检索知识库") };
  const first = await askInConversation("现在是一点", emptyConversation, options);
  let conversation = first.conversation;
  for (let index = 0; index < 30; index++) {
    conversation = appendTurn(conversation, `另一条消息 ${index}`, "收到。".repeat(400));
  }
  assert.ok(conversationSchema.safeParse(conversation).success);
  assert.ok(!conversation.turns.some(({ question }) => question === "现在是一点"));
  assert.equal(conversation.memory, memory);
  const followup = await askInConversation("现在几点？", conversation, options);
  assert.match(followup.answer, /现在是一点/);
  const other = await askInConversation("现在几点？", emptyConversation, options);
  assert.match(other.answer, /还没有提供时间/);
});

test("无法确定追问指代时先澄清，急症追问沿用急救指引", async () => {
  const conversation: Conversation = {
    stage: "arrival",
    topic: "取号和报到",
    turns: [{ question: "线上挂号后怎么报到？", answer: "按预约凭证要求取号，然后到候诊区报到。" }],
  };
  const clarified = await askInConversation("这个步骤能跳过吗？", conversation, {
    model: new ScriptedChatModel({ responses: [
      JSON.stringify({ route: "process_consultation", query: null, stage: "arrival", topic: null }),
    ] }),
    retrieve: async () => assert.fail("没确认步骤前无需检索"),
  });
  assert.match(clarified.answer, /哪个办理步骤/);
  assert.equal(clarified.conversation.topic, conversation.topic);
  assert.equal(clarified.conversation.turns.at(-1)?.question, "这个步骤能跳过吗？");

  const emergency = await askInConversation("那明早再去呢？", {
    ...emptyConversation,
    turns: [{ question: "老人突然说话含糊，需要去急诊吗？", answer: "请立即联系当地急救服务。" }],
  }, {
    model: new ScriptedChatModel({ responses: [
      JSON.stringify({ route: "emergency_guidance", query: null, stage: "unknown", topic: null }),
    ] }),
    retrieve: async () => assert.fail("急救联络指引无需检索服务文档"),
  });
  assert.equal(emergency.route, "out_of_scope");
  assert.match(emergency.answer, /^请立即联系当地急救服务/);
});

test("流式回答补充检索时重置草稿，最后保存已验证引用的答案", async () => {
  const searchQuery = "复诊专用预约入口";
  class SupplementingModel extends ScriptedChatModel {
    toolBindings: number[] = [];

    override bindTools(tools: unknown[] = []) {
      this.toolBindings.push(tools.length);
      return this;
    }

    override async *_streamResponseChunks(...args: Parameters<ScriptedChatModel["_streamResponseChunks"]>) {
      if (args[0].some((message) => ToolMessage.isInstance(message) && message.tool_call_id === "followup_search")) {
        yield* super._streamResponseChunks(...args);
        return;
      }
      const draft = new ChatGenerationChunk({ text: "草稿", message: new AIMessageChunk("草稿") });
      const toolCall = new ChatGenerationChunk({
        text: "",
        message: new AIMessageChunk({
          content: "",
          tool_call_chunks: [{
            id: "followup_search", index: 0, name: "search_knowledge", args: JSON.stringify({ query: searchQuery }),
          }],
        }),
      });
      for (const chunk of [draft, toolCall]) {
        yield chunk;
        await args[2]?.handleLLMNewToken(chunk.text, undefined, undefined, undefined, undefined, { chunk });
      }
    }
  }

  const question = "怎么预约复诊？";
  const answer = "请先查看复诊通知。[KB-REG-008]";
  const model = new SupplementingModel({ responses: [
    JSON.stringify({ route: "process_consultation", query: question, stage: "unknown", topic: "复诊预约" }),
    answer,
  ] });
  const outputs: AnswerOutput[] = [];
  const searches: string[] = [];
  const result = await askInConversation(question, emptyConversation, {
    model,
    retrieve: async (query) => {
      searches.push(query);
      const id = query === searchQuery ? "KB-REG-008" : "KB-REG-001";
      return [{ id, text: "从预约入口办理。", source: `${id}.md`, sourceId: "demo", score: 1 }];
    },
    onOutput: (output) => { outputs.push(output); },
  });
  assert.deepEqual(searches, [question, searchQuery]);
  assert.deepEqual(model.toolBindings, [1, 0]);
  assert.deepEqual(outputs.slice(0, 2), [{ type: "delta", text: "草稿" }, { type: "reset" }]);
  assert.ok(outputs.length > 3);
  assert.equal(outputs.slice(2).map((output) => output.type === "delta" ? output.text : "").join(""), answer);
  assert.equal(result.answer, answer);
  assert.deepEqual(result.conversation.turns, [{ question, answer }]);
});
