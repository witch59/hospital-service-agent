import { mkdir, writeFile } from "node:fs/promises";
import { parseArgs } from "node:util";
import { dataset, expected, hash, read, type AgentRecord, type AgentRun, type Meta } from "./benchmark.js";
import { percentile, retrievalScores, serviceCases, type Ranking, type RetrievalRun } from "./metrics.js";
import type { EvaluationCase } from "../src/agent/evaluation.js";

const pct = (a: number, n: number) => n ? `${(100 * a / n).toFixed(2)}%` : "—";
const rate = (a: number, n: number) => n ? `${a}/${n}（${pct(a, n)}）` : "—";
const cell = (v: string) => v.replaceAll("|", "\\|").replace(/\s+/g, " ").trim();
const number = (x: number) => Number(x.toFixed(4));
const weights = (v: number) => `${number(v)} / ${number(1 - v)}`;

async function publish(name: string, text: string, records: unknown[]) {
  await mkdir("reports", { recursive: true });
  await writeFile(`reports/${name}.jsonl`, records.map(r => JSON.stringify(r)).join("\n") + "\n");
  await writeFile(`reports/${name}.md`, text.trim() + "\n");
  console.log(`已生成 reports/${name}.md 和逐题 JSONL`);
}

function validate(meta: Meta, current: Meta, records: { id: string }[], rows: EvaluationCase[]) {
  if (Object.entries(current).some(([key, value]) => meta[key as keyof Meta] !== value)
    || hash(records.map(r => r.id)) !== hash(rows.map(r => r.id))) {
    throw new Error(`${meta.filename} 的数据、配置或记录不完整，请核对本次实验`);
  }
}

function configLine(m: Meta) {
  return `知识库共 ${m.documents} 篇。向量模型 ${m.embedding}（${m.dimension} 维），Milvus 余弦阈值 ${m.minScore}，配置权重（向量 / BM25）为 ${weights(m.vectorWeight)}，K = ${m.topK}。`;
}

function versions(meta: Meta) {
  return `- ${meta.filename} 的 SHA-256 为 \`${meta.dataset}\`
- 解析后的知识库 SHA-256 为 \`${meta.corpus}\``;
}

async function retrievalReport() {
  const { dev, test, selected, started, finished } = await read<RetrievalRun>("retrieval");
  const devData = await dataset("eval-cases.jsonl");
  const testData = await dataset();
  validate(dev.meta, devData.meta, dev.records, serviceCases(devData.rows));
  validate(test.meta, testData.meta, test.records, serviceCases(testData.rows));
  const { topK: k } = test.meta;
  const grid = Object.keys(dev.records[0].rankings).filter(key => key !== "configured").sort((a,b) => +a - +b);
  const modes = [
    ["0", "BM25"], ["1", "向量"], ["configured", "当前配置"],
    [String(selected), "开发集选定权重"], ["unfiltered", "当前配置，去掉意图过滤"],
  ];
  function table(records: Ranking[], entries: string[][], depth: number) {
    return `| 方案 | Hit@1 | Hit@${depth} | 全部命中@${depth} | 文档召回@${depth} | MRR@${depth} |
|---|---:|---:|---:|---:|---:|
${entries.map(([key, label]) => {
  const s = retrievalScores(records, key, depth);
  return `| ${label} | ${rate(s.first,s.n)} | ${s.any}/${s.n} | ${rate(s.all,s.n)} | ${s.found}/${s.total} | ${s.mrr.toFixed(4)} |`;
}).join("\n")}`;
  }
  const mixed = retrievalScores(test.records, "configured", k);
  const vec = retrievalScores(test.records, "1", k);
  const delta = mixed.all - vec.all;
  const chosen = retrievalScores(dev.records, String(selected), k);
  const ties = grid.filter(key => {
    const s = retrievalScores(dev.records, key, k);
    return s.all === chosen.all && s.mrr === chosen.mrr && s.first === chosen.first;
  });
  const cases = (items: Ranking[], rows: EvaluationCase[]) => items.flatMap(({ id, gold, rankings }) => {
    const ranks = (key: string) => gold.map(doc => rankings[key].indexOf(doc) + 1 || "未命中").join("、");
    const relevant = ["0","1","configured"].map(ranks);
    if (ranks("1") === ranks("configured") && !relevant.some(r => r.includes("未命中"))) return [];
    return [`| ${id} | ${cell(rows.find(r => r.id === id)!.query)} | ${gold.join("、")} | ${relevant.join(" | ")} |`];
  });
  const examples = [...cases(dev.records, devData.rows), ...cases(test.records, testData.rows)];
  const multi = test.records.filter(r => r.gold.length > 1);
  const depths = [...new Set([1, 3, 4, k].filter(depth => depth <= k))];
  await publish("retrieval", `# 检索消融实验

在 ${test.records.length} 条回归检索题中，当前配置的前 ${k} 条结果找全了 ${mixed.all} 题的预期文档，纯向量找全 ${vec.all} 题，差值为 ${delta} 题。两者的 MRR@${k} 分别为 ${mixed.mrr.toFixed(4)} 和 ${vec.mrr.toFixed(4)}。本实验仅测原始问题的文档排序，不涉及生成和证据核对。

## 回归集结果

${configLine(test.meta)} 使用 ${test.size} 题中的 ${test.records.length} 道服务题，包含 ${multi.length} 道多文档题、${mixed.total} 个文档标注。转人工与超范围问题不计入检索分母。

${table(test.records, modes, k)}

除最后一行外，所有方案都在标注意图范围内检索。最后一行在全库检索，用于单独衡量意图过滤的影响。真实路由和改写的影响见[端到端报告](agent.md)。

## 开发集选参

开发集 ${dev.size} 题中有 ${dev.records.length} 道检索题。按向量权重从 0 到 1、步长 0.1 扫描。依次比较全部命中题数、MRR、首位命中题数，仍同分时取较大的向量权重。最高分对应的向量权重为 ${ties.join("、")}，按规则选用 ${weights(selected)} 作对照。实验不会改写应用配置。

${table(dev.records, grid.map(key => [key, weights(+key)]), k)}

## 截断深度与多文档题

基于当前配置的同一份排序截断，未重新检索。多文档题需找全所有预期文档。

| 深度 | 全部题找全 | 多文档题找全 | 文档召回率 |
|---|---:|---:|---:|
${depths.map(depth => {
  const s = retrievalScores(test.records, "configured", depth);
  return `| ${depth} | ${rate(s.all,s.n)} | ${multi.length ? rate(retrievalScores(multi,"configured",depth).all,multi.length) : "—"} | ${rate(s.found,s.total)} |`;
}).join("\n")}

## 排名变化与漏召回

列出纯向量和当前配置的预期文档排名不同，或任一基线未找全的题。多篇文档的名次与标注顺序一致。case 开头来自开发集，test 开头来自回归集。

| 编号 | 原始问题 | 预期文档 | BM25 名次 | 向量名次 | 当前配置名次 |
|---|---|---|---|---|---|
${examples.join("\n") || "| — | 无差异 | — | — | — | — |"}

## 方法与复现

- 同一问题与过滤条件共享向量及 BM25 候选池，每路最多 ${Math.max(20, 3*k)} 条。单路取前 K 条，双路按文档编号合并，各路贡献为权重除以（60 + 从 1 开始的名次）。固定候选池便于比较排序，不用于比较耗时。
- Hit 衡量至少命中一篇的题目比例，全部命中要求所有预期文档都在前 K。文档召回按命中文档标注总数除以标注总数计算。MRR 对每题首篇正确文档名次取倒数后求平均，未命中记 0。
- 两份数据集没有完全相同的问句。知识库规模小，回归集参与过迭代，不能从本次结果推断真实流量的准确率或最佳权重。
- 在项目根目录运行 \`pnpm eval:retrieval\` 和 \`pnpm eval:report --retrieval-only\`。[逐题排序](retrieval.jsonl)中的数字键表示向量权重，configured 为当前配置，unfiltered 为移除意图过滤。
- 运行时间（UTC）为 ${started} 至 ${finished}。
- ${dev.meta.filename} 的 SHA-256 为 \`${dev.meta.dataset}\`
${versions(test.meta)}`, [...dev.records, ...test.records]);
}

const { values } = parseArgs({ options: { "retrieval-only": { type: "boolean" } } });
async function agentReport() {
  const run = await read<AgentRun>("agent");
  if (!run.finished) throw new Error("端到端评测尚未完成，请等待或执行 pnpm eval:agent --resume");
  const { rows, meta } = await dataset();
  validate(run.meta, meta, run.records, rows);
  const cases = run.records.map((record, index) => {
    const row = rows[index];
    const gold = row.expected_doc_ids;
    const routed = record.actual === expected(row);
    const found = routed && gold.every(id => record.retrieved.includes(id));
    const cited = found && gold.every(id => record.cited.includes(id))
      && record.cited.every(id => record.retrieved.includes(id));
    const passed = record.assessment.verdict === "passed";
    return { row, record, gold, routed, found, cited, passed };
  });
  type Cases = typeof cases;
  const labels = [
    ["process_consultation", "流程咨询"], ["wayfinding", "院内导引"], ["human_handoff", "转人工"],
    ["out_of_scope", "普通超范围"], ["emergency_guidance", "急救引导"],
  ];
  const verdicts = [
    ["passed", "通过"], ["routing_error", "路由错误"], ["retrieval_miss", "预期文档未找全"],
    ["citation_error", "预期引用遗漏或无效"], ["unsupported_answer", "证据不足或未解决问题"],
    ["review_required", "核对失败，待复核"], ["runtime_error", "运行失败"],
  ];
  const service = cases.filter(c => c.gold.length);
  const direct = cases.filter(c => !c.gold.length);
  const failures = cases.filter(c => !c.passed);
  const judged = service.filter(c => c.record.assessment.judgment);
  const rejudged = cases.filter(c => c.record.initialReview);
  const attempts = rejudged.reduce((total,c) => total + (c.record.reviewAttempts ?? 1), 0);
  const count = (items: Cases, key: "routed" | "passed" | "found" | "cited") => items.filter(c => c[key]).length;
  const score = (items: Cases, key: "routed" | "passed" | "found" | "cited") => rate(count(items,key), items.length);
  const groups: [string, Cases][] = [
    ...labels.map(([label, name]): [string, Cases] => [name, cases.filter(c => expected(c.row) === label)]),
    ["合计", cases],
  ];
  const supported = count(judged,"passed");
  const noClaims = judged.filter(c => !c.passed && !c.record.assessment.judgment?.unsupportedClaims.length);
  const scope = judged.filter(c => !c.passed && /虚构|演示主院区|演示院区/.test(c.record.assessment.reason));
  const critical = "emergency_guidance";
  const fp = cases.filter(c => expected(c.row) !== critical && c.record.actual === critical);
  const fn = cases.filter(c => expected(c.row) === critical && !c.routed);
  const ids = (items: Cases) => items.map(c => c.row.id).join("、") || "无";
  const timing: [string, Cases][] = [["服务题", service], ["直接回复题", direct], ["总体", cases]];
  const reason = (r: AgentRecord) => {
    const { verdict, reason } = r.assessment;
    if (verdict === "runtime_error" || verdict === "review_required") {
      return /429|limit exceeded/i.test(reason) ? "模型限流" : /timeout|timed out/i.test(reason) ? "请求超时" : "详见本地运行记录";
    }
    return cell(reason);
  };
  await publish("agent", `# 医院服务 Agent 端到端评测

共 ${cases.length} 道单轮回归题，严格通过率为 **${score(cases,"passed")}**。其中需要检索并生成答案的服务题通过 ${score(service,"passed")}，直接回复题的路由通过 ${score(direct,"passed")}。两组通过条件不同，整体通过率不能解读为事实准确率。

## 分组结果

| 预期类别 | 路由正确 | 端到端通过 |
|---|---:|---:|
${groups.map(([label, items]) => `| ${label} | ${score(items,"routed")} | ${score(items,"passed")} |`).join("\n")}

急救引导漏判 ${fn.length} 题（${ids(fn)}），误报 ${fp.length} 题（${ids(fp)}）。急救标签与普通超范围双向区分。急救题数量有限，结果不能验证临床安全性。

## 服务题各阶段

各阶段保留上一阶段通过的题，以全部 ${service.length} 道服务题作分母。召回统计本轮实际交给模型的全部文档，含改写、并行检索和补充检索，不能与[固定意图的 Top-K 检索](retrieval.md)直接等同。

| 累计要求 | 满足题数 |
|---|---:|
| 返回正确路由 | ${score(service,"routed")} |
| 找全预期文档 | ${score(service,"found")} |
| 答案引用全部预期文档且引用均有效 | ${score(service,"cited")} |
| 证据核对通过 | ${score(service,"passed")} |

有效核对判定中通过 ${rate(supported,judged.length)}。核对模型既检查事实依据，也检查问题是否解决。${noClaims.length} 道未通过的题未列出具体无依据陈述（${ids(noClaims)}），需区分资料缺口、回答不完整与编造。多文档服务题通过 ${score(service.filter(c => c.gold.length > 1),"passed")}。

首次通过 ${rate(count(cases,"passed") - count(rejudged,"passed"),cases.length)}。因评审请求失败或返回格式无效，${rejudged.length} 题（${ids(rejudged)}）在保留原答案的前提下共补核 ${attempts} 次。有效评审结果不再重评。补核通过 ${count(rejudged,"passed")} 题，最终判定见下表。

## 失败归因

评审理由中有 ${scope.length} 题提到虚构或演示院区（${ids(scope)}）。生成提示允许把演示布局作为默认院区，评审却只看到问题、回答与引用原文。涉及地点时应先统一适用范围，再区分地点错误与限定条件遗漏。这里按评语关键词统计，保留原始判定。

每题只记一个结果。运行失败与待复核均留在分母内，不计通过。未返回最终答案时无法统计中间路由成功，路由正确率按全部输入保守计分。

| 结果 | 题数 | 占全部题目 |
|---|---:|---:|
${verdicts.map(([verdict,label]) => {
  const n = cases.filter(c => c.record.assessment.verdict === verdict).length;
  return `| ${label} | ${n} | ${pct(n,cases.length)} |`;
}).join("\n")}

| 编号 | 问题 | 首个未通过阶段 | 判定依据 |
|---|---|---|---|
${failures.map(({row,record}) => `| ${row.id} | ${cell(row.query)} | ${record.assessment.verdict} | ${reason(record)} |`).join("\n") || "| — | 无失败样例 | — | — |"}

## 请求耗时

从调用 runQuestion 到返回或失败，含模型请求、流式生成和内置重试，不含离线证据核对。按预期类别分组，以最近秩法计算分位数。网络、限流和本机负载都会影响结果。

| 组别 | 题数 | P50（秒） | P95（秒） |
|---|---:|---:|---:|
${timing.map(([name, items]) => {
  const times = items.map(c => c.record.elapsedMs);
  return `| ${name} | ${items.length} | ${(percentile(times,.5)/1000).toFixed(2)} | ${(percentile(times,.95)/1000).toFixed(2)} |`;
}).join("\n")}

## 实验条件与限制

- 每题从空会话调用真实流式 Agent。使用 ${run.meta.router} 做路由与改写，${run.meta.model} 生成答案并独立发起一轮证据核对。生成与评审同模型可能存在偏差。转人工和拒答分支只检查路由，未测工单办理、多轮记忆或人工满意度。
- ${configLine(meta)}
- 回归集参与过开发，部分问法与提示词示例接近，例如 test-151。结果用于回归比较，不代表盲测泛化能力。每题一次评测，模型输出可能波动。
- 运行 \`pnpm eval:agent --concurrency ${run.meta.concurrency}\`，待核对题可执行一次 \`pnpm eval:agent --rejudge\`，最后执行 \`pnpm eval:report\`。[逐题结果](agent.jsonl)含预期与实际路由、文档、引用、判定与耗时。本地原始记录另含答案、查询改写及证据核对细节。
- 首轮起止时间（UTC）为 ${run.started} 至 ${run.finished}，并发数 ${run.meta.concurrency}。起止时间可跨越断点续跑的间隔，该间隔不计入请求耗时。
- Agent 与评分相关源码指纹为 \`${run.meta.version}\`。
${versions(meta)}`, cases.map(({row,record}) => ({
    id: row.id, expected: expected(row), actual: record.actual ?? null, gold: row.expected_doc_ids,
    retrieved: record.retrieved, cited: record.cited, elapsedMs: record.elapsedMs, judgeMs: record.judgeMs,
    verdict: record.assessment.verdict, ...(record.initialReview ? { initialVerdict: "review_required", reviewAttempts: record.reviewAttempts ?? 1 } : {}),
    ...(record.assessment.verdict !== "passed" ? { reason: reason(record) } : {}),
  })));
}

await retrievalReport();
if (!values["retrieval-only"]) await agentReport();
