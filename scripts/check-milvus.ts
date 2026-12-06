import { config } from "../src/config.js";
import { checkStatus, closeMilvus, getMilvus, target } from "../src/knowledge/milvus.js";

try {
  const milvus = getMilvus();
  const health = await milvus.checkHealth();
  if (!health.isHealthy) throw new Error(`Milvus 健康检查失败：${health.reasons.join("，")}`);
  const databases = await milvus.listDatabases();
  checkStatus(databases.status, "列出 Milvus 数据库");
  const databaseExists = databases.db_names.includes(target.db_name);
  let collectionExists = false;
  if (databaseExists) {
    const collection = await milvus.hasCollection(target);
    checkStatus(collection.status, "检查医院知识库集合");
    collectionExists = collection.value.valueOf();
  }
  console.log({
    healthy: true,
    address: config.milvusAddress,
    database: target.db_name,
    databaseExists,
    collection: target.collection_name,
    collectionExists,
  });
} catch (error) {
  console.error(error instanceof Error ? error.message : String(error));
  process.exitCode = 1;
} finally {
  closeMilvus();
}
