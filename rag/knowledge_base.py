"""
RAG 故障知识库
支持两种检索模式：
  1. keyword 模式（默认）: 基于关键词匹配，离线可用，面试演示首选
  2. chromadb 模式: 基于向量检索，需要首次运行时下载嵌入模型
"""
import json
import hashlib
from pathlib import Path


class FaultKnowledgeBase:
    def __init__(self, mode: str = "keyword"):
        """
        mode: "keyword" 或 "chromadb"
        """
        self.mode = mode
        self.cases = []

        if mode == "chromadb":
            import chromadb
            from chromadb.utils import embedding_functions
            from config import APP_ENV, CHROMA_PERSIST_DIR, CHROMA_COLLECTION
            self.client = chromadb.PersistentClient(path=CHROMA_PERSIST_DIR)
            # 优先用 Ollama 中文 Embedding 模型，不可用则降级为内置模型
            try:
                self.ef = embedding_functions.OllamaEmbeddingFunction(
                    url="http://localhost:11434",
                    model_name="shaw/dmeta-embedding-zh",
                )
                # 测试连通性
                self.ef(["测试"])
                print("[RAG] 使用 Ollama dmeta-embedding-zh 中文模型")
            except Exception as exc:
                if APP_ENV in {"staging", "production"}:
                    raise RuntimeError(
                        "生产向量检索需要已批准的本地 Ollama embedding 服务；禁止自动下载默认模型"
                    ) from exc
                self.ef = embedding_functions.DefaultEmbeddingFunction()
                print("[RAG] Ollama 不可用，降级为 ChromaDB 内置模型")
            self.collection = self.client.get_or_create_collection(
                name=CHROMA_COLLECTION,
                embedding_function=self.ef,
                metadata={"hnsw:space": "cosine"},
            )

    def load_cases(self, json_path: str = None):
        """从 JSON 文件加载故障案例"""
        if json_path is None:
            json_path = str(Path(__file__).parent / "data" / "fault_cases.json")

        case_file = Path(json_path)
        raw_content = case_file.read_bytes()
        from config import APP_ENV, FAULT_KNOWLEDGE_VERSION
        self.content_sha256 = hashlib.sha256(raw_content).hexdigest()
        if APP_ENV in {"staging", "production"} and self.content_sha256.lower() != FAULT_KNOWLEDGE_VERSION.lower():
            raise RuntimeError("故障案例文件摘要与已批准的 FAULT_KNOWLEDGE_VERSION 不一致")
        self.cases = json.loads(raw_content.decode("utf-8"))

        if self.mode == "chromadb":
            self._load_to_chroma()

        print(f"[RAG] 已加载 {len(self.cases)} 条故障案例 (模式: {self.mode})")

    def _load_to_chroma(self):
        """加载案例到 ChromaDB"""
        documents, metadatas, ids = [], [], []
        for case in self.cases:
            doc_text = (
                f"故障类型: {case['fault_type']}\n"
                f"症状表现: {case['symptoms']}\n"
                f"根本原因: {case['root_cause']}\n"
                f"解决方案: {case['solution']}"
            )
            documents.append(doc_text)
            metadatas.append({
                "fault_id": case["id"],
                "fault_type": case["fault_type"],
                "severity": case["severity"],
                "affected_sensors": ",".join(case["affected_sensors"]),
                "solution": case["solution"],
            })
            ids.append(case["id"])
        self.collection.upsert(documents=documents, metadatas=metadatas, ids=ids)

    def query(self, symptom_text: str, n_results: int = 3) -> list[dict]:
        """根据症状检索最相关的故障案例"""
        if self.mode == "chromadb":
            return self._query_chroma(symptom_text, n_results)
        return self._query_keyword(symptom_text, n_results)

    def _query_chroma(self, symptom_text: str, n_results: int) -> list[dict]:
        """ChromaDB 向量检索"""
        results = self.collection.query(
            query_texts=[symptom_text], n_results=n_results,
            include=["documents", "metadatas", "distances"],
        )
        cases = []
        for i in range(len(results["ids"][0])):
            cases.append({
                "fault_id": results["ids"][0][i],
                "document": results["documents"][0][i],
                "distance": results["distances"][0][i],
                **results["metadatas"][0][i],
            })
        return cases

    def _query_keyword(self, symptom_text: str, n_results: int) -> list[dict]:
        """多信号加权离线检索：传感器集合特异性 + 设备类型 + 异常方向 + 中文 2-gram/特征词。"""
        import re

        text_lower = symptom_text.lower()
        known_sensors = ("temperature", "vibration", "pressure", "rpm")
        query_sensors = {s for s in known_sensors if s in text_lower}

        # 提取查询中的异常方向信号
        q_high = bool(re.search(r"超过上限|升高|偏高|过高|超压|上升|突增|超速|过热", symptom_text))
        q_low = bool(re.search(r"低于下限|下降|不足|过低|跌落|跌破|归零|偏低|低温", symptom_text))
        q_invalid = bool(re.search(r"无效|nan|非有限|冻结|丢包|跳变", text_lower))

        # 先剔除固定模板短语，避免切出“过上”“于下”等模板噪音 2-gram
        clean_text = re.sub(r"出现以下异常|出现异常|超过上限|低于下限|设备|读数", " ", symptom_text)
        zh_runs = re.findall(r"[\u4e00-\u9fff]{2,}", clean_text)
        q_bigrams = set()
        for run in zh_runs:
            for i in range(len(run) - 1):
                q_bigrams.add(run[i : i + 2])

        scored = []
        for idx, case in enumerate(self.cases):
            score = 0.0
            case_sensors = set(case.get("affected_sensors", []))

            # 1. 传感器集合匹配（命中数 + Jaccard 特异性，兼顾复合故障与单测点精确匹配）
            if query_sensors:
                inter = query_sensors & case_sensors
                if inter:
                    jaccard = len(inter) / len(query_sensors | case_sensors)
                    score += len(inter) * 3.0 + jaccard * 2.0

            # 2. 设备类型匹配
            for dev in case.get("device_types", []):
                if dev.lower() in text_lower:
                    score += 2.0
                    break

            # 3. 异常方向一致性
            sym = case["symptoms"]
            c_high = bool(re.search(r">|超过上限|升高|偏高|过高|超压|上升|突增|超速|过热|增大|加剧", sym))
            c_low = bool(re.search(r"<|低于下限|下降|不足|过低|跌落|跌破|归零|偏低|低温", sym))
            c_invalid = bool(re.search(r"无效|nan|非有限|冻结|跳变|归零", sym.lower()))

            if q_high and c_high:
                score += 2.0
            elif q_high and c_low and not c_high:
                score -= 2.5

            if q_low and c_low:
                score += 2.0
            elif q_low and c_high and not c_low:
                score -= 2.5

            if q_invalid and c_invalid:
                score += 4.0

            # 4. 故障类型直接命中
            for char_group in case["fault_type"].split("/"):
                if char_group and char_group in symptom_text:
                    score += 8.0

            # 5. 中文 2-gram 细粒度匹配（故障类型 + 症状 + 根因）
            if q_bigrams:
                case_blob = f"{case['fault_type']} {case['symptoms']} {case['root_cause']}"
                hits = sum(1 for bg in q_bigrams if bg in case_blob)
                score += min(hits * 1.2, 10.0)

            if score > 0:
                doc_text = (
                    f"故障类型: {case['fault_type']}\n"
                    f"症状表现: {case['symptoms']}\n"
                    f"根本原因: {case['root_cause']}\n"
                    f"解决方案: {case['solution']}"
                )
                scored.append({
                    "fault_id": case["id"],
                    "fault_type": case["fault_type"],
                    "severity": case["severity"],
                    "affected_sensors": ",".join(case["affected_sensors"]),
                    "solution": case["solution"],
                    "document": doc_text,
                    "distance": round(max(0.01, 1.0 - min(score, 15.0) / 15.5), 4),
                    "score": round(score, 3),
                    "_order": idx,
                })

        scored.sort(key=lambda x: (-x["score"], x["_order"]))
        for item in scored:
            item.pop("_order", None)
        return scored[:n_results] if scored else [self._default_case()]

    def _default_case(self) -> dict:
        """无匹配时的默认返回"""
        return {
            "fault_id": "UNKNOWN",
            "fault_type": "未知故障",
            "severity": "中",
            "affected_sensors": "",
            "solution": "建议人工现场排查，记录异常参数后反馈至知识库",
            "document": "知识库中未找到匹配的故障模式",
            "distance": 1.0,
            "score": 0,
        }

    def add_documents(self, chunks: list[dict]) -> int:
        """
        将文档分块写入 ChromaDB 向量库
        chunks: [{"text": "...", "metadata": {"source": "文件名", ...}}, ...]
        返回: 写入的分块数量
        """
        if self.mode != "chromadb":
            raise RuntimeError("文档入库仅支持 chromadb 模式，请使用 mode='chromadb'")

        documents, metadatas, ids = [], [], []
        for i, chunk in enumerate(chunks):
            doc_id = f"doc_{chunk['metadata'].get('source', 'unknown')}_{i}"
            documents.append(chunk["text"])
            metadatas.append({
                "source": chunk["metadata"].get("source", "unknown"),
                "type": chunk["metadata"].get("type", "document"),
                "fault_type": "文档知识",
                "severity": "未知",
                "affected_sensors": "",
                "solution": "",
            })
            ids.append(doc_id)

        self.collection.upsert(documents=documents, metadatas=metadatas, ids=ids)
        return len(chunks)

    def ingest_file(self, file_path: str, chunk_size: int = 500, chunk_overlap: int = 50) -> int:
        """
        一条龙：解析文件 → 分块 → 写入 ChromaDB
        返回: 写入的分块数量
        """
        from rag.document_parser import parse_file

        chunks = parse_file(file_path, chunk_size, chunk_overlap)
        count = self.add_documents(chunks)
        print(f"[RAG] 文件 {Path(file_path).name} 已入库: {count} 个分块")
        return count

    def get_stats(self) -> dict:
        """获取知识库统计信息"""
        if self.mode == "chromadb":
            total = self.collection.count()
            # 获取所有文档的来源
            results = self.collection.get(include=["metadatas"])
            sources = set()
            for meta in results["metadatas"]:
                if meta.get("source"):
                    sources.add(meta["source"])
            return {
                "mode": "chromadb",
                "total_documents": total,
                "sources": sorted(sources),
            }
        return {
            "mode": "keyword",
            "total_documents": len(self.cases),
            "sources": ["fault_cases.json"],
        }

    def build_symptom_text(self, sensor_data: dict, anomaly_info: dict) -> str:
        """将传感器数据和异常信息转换为自然语言症状描述"""
        sensors = sensor_data.get("sensors", {})
        device = sensor_data.get("device_id", "未知设备")
        anomalies = anomaly_info.get("anomaly_details", [])

        parts = [f"设备 {device} 出现以下异常:"]
        for a in anomalies:
            sensor = a["sensor"]
            value = a["value"]
            threshold = a["threshold"]
            direction = "超过上限" if a["type"] == "high" else "低于下限"
            parts.append(f"- {sensor} 读数 {value}，{direction} {threshold}")

        return "\n".join(parts)
