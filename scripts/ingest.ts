import { ConsistencyLevelEnum } from "@zilliz/milvus2-sdk-node";
import { config } from "../src/config.js";
import { embeddingText, loadServiceDocuments } from "../src/knowledge/documents.js";
import { embeddings, validateVector } from "../src/knowledge/embeddings.js";
import { checkStatus, closeMilvus, ensureCollection, getMilvus, target } from "../src/knowledge/milvus.js";

async function ingest() {
  const documents = await loadServiceDocuments();
  console.log(`读取到 ${documents.length} 篇医院服务文档，正在生成向量。`);
  const rows = [];
  const batchSize = 8;
  for (let offset = 0; offset < documents.length; offset += batchSize) {
    const batch = documents.slice(offset, offset + batchSize);
    const vectors = await embeddings.embedDocuments(batch.map(embeddingText));
    if (vectors.length !== batch.length) throw new Error("向量数量与文档数量不一致");
    for (const [index, document] of batch.entries()) {
      const { id, source, source_id, intent } = document.metadata;
      rows.push({
        id, source, source_id, intent,
        text: document.pageContent,
        model: config.embeddingModel,
        embedding: validateVector(vectors[index]),
      });
    }
  }

  await ensureCollection();
  const milvus = getMilvus();
  for (let offset = 0; offset < rows.length; offset += 100) {
    const result = await milvus.upsert({ ...target, data: rows.slice(offset, offset + 100) });
    checkStatus(result.status, "写入医院知识库");
  }
  const flushed = await milvus.flushSync({ db_name: target.db_name, collection_names: [target.collection_name] });
  checkStatus(flushed.status, "持久化医院知识库");
  checkStatus(await milvus.loadCollectionSync(target), "加载医院知识库");
  for (let offset = 0; offset < rows.length; offset += 100) {
    const ids = rows.slice(offset, offset + 100).map((row) => row.id);
    const result = await milvus.query({
      ...target,
      expr: `id in ${JSON.stringify(ids)} and model == ${JSON.stringify(config.embeddingModel)}`,
      output_fields: ["id"],
      consistency_level: ConsistencyLevelEnum.Strong,
      limit: ids.length,
    });
    checkStatus(result.status, "回读医院知识库");
    const found = new Set(result.data.map((row) => row.id));
    if (ids.some((id) => !found.has(id))) throw new Error("回读结果缺少已导入的文档");
  }
  console.log(`已导入并回读 ${rows.length} 篇文档（${config.embeddingDimension} 维），集合 ${target.db_name}.${target.collection_name}。`);
}

try {
  await ingest();
} catch (error) {
  console.error(error);
  process.exitCode = 1;
} finally {
  closeMilvus();
}
