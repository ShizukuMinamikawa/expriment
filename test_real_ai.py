# test_real_ai.py
import os
import sys
import shutil
import time
from mas.common import MASMessage
from mas.memory.mas_memory.GMemory import GMemory
from openai import OpenAI

# ... (环境配置代码同前，确保 sys.path 和 API Key 正确) ...
# 为了节省篇幅，这里假设你已经配好了环境，直接写核心逻辑
root_path = os.path.dirname(os.path.abspath(__file__))
if root_path not in sys.path: sys.path.insert(0, root_path)
os.environ["OPENAI_API_BASE"] = "https://api.deepseek.com"
os.environ["OPENAI_API_KEY"] = "sk-54af77d486b24997bab13355db70197b"

# 简单的 Mock 类
class DeepSeekLLM:
    def __init__(self): 
        self.client = OpenAI(api_key=os.environ["OPENAI_API_KEY"], base_url=os.environ["OPENAI_API_BASE"])
    def __call__(self, messages, **kwargs): return "0" # 这里的返回值不重要
class MockEmbedding:
    def embed_documents(self, texts): return [[0.1] * 768 for _ in texts]
    def embed_query(self, text): return [0.1] * 768

# 初始化
test_dir = os.path.join(root_path, "test_real_ai_workspace")
if os.path.exists(test_dir): shutil.rmtree(test_dir, ignore_errors=True)
os.makedirs(test_dir, exist_ok=True)

mock_config = {
    'working_dir': test_dir,
    'llm_config': {"model": "deepseek-chat", "api_key": os.environ["OPENAI_API_KEY"]},
    'memory_k': 3,
    'hop': 1
}

print(">>> 初始化 A-Mem (Real AI Version)...")
memory = GMemory("test_agent", mock_config, DeepSeekLLM(), MockEmbedding())

# === 关键测试：非 Apple 场景 ===
# 场景：电脑维护
# 1. 存入：电脑过热的现象
msg1 = MASMessage(task_main="My computer is overheating and shutting down frequently.", label=True)
# 2. 存入：清理灰尘的解决方案 (没有直接关键词重叠，必须靠逻辑推理)
msg2 = MASMessage(task_main="Solution: Clean the dust from the CPU fan to improve airflow.", label=True)

print("\n>>> [1] 存入 '电脑过热'...")
memory.add_memory(msg1)

time.sleep(2) # 等待 API

print("\n>>> [2] 存入 '清理灰尘' (DeepSeek 应该能发现它是上一条的解决方案)...")
memory.add_memory(msg2)

print("\n>>> [3] 检索 'computer shutdown'...")
success, failed, insights = memory.retrieve_memory("Why is my computer shutting down?", successful_topk=2, insight_topk=10)

print("-" * 30)
found_link = False
for insight in insights:
    print(f"Insight: {insight}")
    if "Clean the dust" in insight:
        found_link = True

if found_link:
    print("\n✅✅✅ 成功！A-Mem 自动联想到了解决方案！")
else:
    print("\n❌ 失败，未发现联想。")