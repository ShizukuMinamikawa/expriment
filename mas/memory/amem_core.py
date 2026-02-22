import json
import os
import uuid
from typing import List, Dict, Any

class MemoryNode:
    def __init__(self, content: str, node_id: str = None, tags: List[str] = None, links: List[str] = None):
        self.id = node_id if node_id else str(uuid.uuid4())[:8]
        self.content = content
        self.tags = tags if tags else []
        self.links = links if links else []
    
    def to_dict(self):
        return {"id": self.id, "content": self.content, "tags": self.tags, "links": self.links}

class AgenticMemorySystem:
    def __init__(self, llm_config: Dict, db_path: str = "amem_evolution_graph.json"):
        self.llm_config = llm_config
        self.db_path = db_path
        self.memory_storage: List[MemoryNode] = self._load_db()
        print(f"【A-Mem】引擎就绪，当前节点: {len(self.memory_storage)}")

    def _load_db(self) -> List[MemoryNode]:
        if os.path.exists(self.db_path):
            with open(self.db_path, "r", encoding="utf-8") as f:
                data = json.load(f)
                return [MemoryNode(d['content'], d['id'], d['tags'], d['links']) for d in data]
        return []

    def _save_db(self):
        with open(self.db_path, "w", encoding="utf-8") as f:
            json.dump([n.to_dict() for n in self.memory_storage], f, ensure_ascii=False, indent=2)

    def process_memory(self, mas_message) -> Any:
        """
        核心进化逻辑：将新记忆存入图谱，并使用 LLM 自动发现与过往记忆的逻辑关联。
        """
        import json
        from openai import OpenAI
        
        # 1. 封装新节点
        new_content = mas_message.task_main
        # 你的 MemoryNode 可能需要 tags, 这里的 tags 暂时留空或由 LLM 生成
        new_node = MemoryNode(content=new_content)
        
        print(f"🧠 [A-Mem] 正在思考记忆关联: {new_content[:30]}...")

        # 2. 筛选候选节点 (Candidate Selection)
        # 为了节省 Token 和时间，我们不通过 LLM 对比全库。
        # 策略：选取“最近存入的 5 个节点”进行深度比对 (利用时间局部性原理)
        # 进阶：如果有向量库，这里应该先搜 Top-K，但为了独立性，我们先用滑动窗口策略
        candidates = self.memory_storage[-5:] if len(self.memory_storage) > 0 else []
        
        # 3. 构建 LLM 请求 (Prompt Engineering)
        if candidates:
            # 构造候选列表文本
            candidate_text = "\n".join([f"[ID: {node.id}] {node.content}" for node in candidates])
            
            prompt = f"""
            You are the memory manager of an intelligent agent.
            
            [New Memory]:
            {new_content}
            
            [Existing Memories]:
            {candidate_text}
            
            Task: Analyze if the [New Memory] has a strong logical connection (Cause-Effect, Prerequisite, Risk Warning, or Similar Procedure) with any of the [Existing Memories].
            
            Return ONLY a JSON list of IDs for the related existing memories. If none, return [].
            Example format: ["id_1", "id_2"]
            """
            
            try:
                # 调用 DeepSeek (复用传入的配置)
                client = OpenAI(
                    api_key=self.llm_config.get("api_key"),
                    base_url="https://api.deepseek.com"
                )
                
                response = client.chat.completions.create(
                    model="deepseek-chat",
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.1
                )
                
                result_text = response.choices[0].message.content
                # 清洗结果，防止 LLM 返回 Markdown 格式
                result_text = result_text.replace("```json", "").replace("```", "").strip()
                related_ids = json.loads(result_text)
                
                # 4. 建立双向连接
                linked_count = 0
                for old_node in candidates:
                    if old_node.id in related_ids:
                        # 建立双向链接
                        if old_node.id not in new_node.links: new_node.links.append(old_node.id)
                        if new_node.id not in old_node.links: old_node.links.append(new_node.id)
                        linked_count += 1
                
                if linked_count > 0:
                    print(f"🔗 [A-Mem] 进化成功！建立了 {linked_count} 条新连接。")
                    
            except Exception as e:
                print(f"⚠️ [A-Mem] 关联分析失败: {e}")

        # 5. 保存并更新元数据
        self.memory_storage.append(new_node)
        self._save_db()
        
        # 将 ID 注入回 mas_message，供后续 GMemory 检索使用
        if not hasattr(mas_message, 'extra_fields'): mas_message.extra_fields = {}
        mas_message.extra_fields['amem_id'] = new_node.id
        mas_message.extra_fields['links'] = json.dumps(new_node.links)
        
        return mas_message

    def retrieve_context(self, amem_id: str, depth: int = 1) -> List[str]:
        """
        根据存入时生成的 amem_id，从进化图中检索关联的记忆。
        支持深度搜索 (BFS)。
        """
        # 使用集合防止循环引用导致死循环
        visited = set()
        # 待访问队列：(节点ID, 当前深度)
        to_visit = [(amem_id, 0)]
        results = []

        while to_visit:
            curr_id, curr_depth = to_visit.pop(0)
            
            # 基础过滤：已访问或超过深度则跳过
            if curr_id in visited or curr_depth > depth:
                continue
            
            visited.add(curr_id)
            
            # 在内存存储中寻找对应节点
            node = next((n for n in self.memory_storage if n.id == curr_id), None)
            
            if node:
                # curr_depth > 0 意味着我们只取“联想”出来的相关记忆，不包含搜索到的那条本身
                # 如果你想包含本身，可以把 > 0 去掉
                if curr_depth > 0:
                    results.append(node.content)
                
                # 将该节点的所有邻居加入待访问队列，深度 +1
                for link_id in node.links:
                    to_visit.append((link_id, curr_depth + 1))
        
        # 去重并返回
        return list(set(results))

    