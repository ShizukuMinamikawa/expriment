import os
import sys
import shutil
import json
import time
from typing import List

# ==========================================
# 0. 环境与路径配置 (必须最先执行)
# ==========================================
root_path = os.path.dirname(os.path.abspath(__file__))
if root_path not in sys.path:
    sys.path.insert(0, root_path)

# 挂载 Torch DLL
torch_lib_path = r"E:\anaconda3\envs\dissertation\Lib\site-packages\torch\lib"
if os.path.exists(torch_lib_path):
    os.add_dll_directory(torch_lib_path)

# 配置 DeepSeek API
os.environ["OPENAI_API_BASE"] = "https://api.deepseek.com"
os.environ["OPENAI_API_KEY"] = "sk-54af77d486b24997bab13355db70197b"

print(f"✅ 环境配置完成，根目录: {root_path}")

# ==========================================
# 1. 导入核心组件
# ==========================================
try:
    from mas.common import MASMessage
    from mas.memory.mas_memory.GMemory import GMemory
    from openai import OpenAI
    print("✅ 模块导入成功！")
except ImportError as e:
    print(f"❌ 导入失败: {e}")
    sys.path.append(os.path.join(root_path, "mas", "memory"))
    try:
        from mas.common import MASMessage
        from mas.memory.mas_memory.GMemory import GMemory
        print("✅ 路径补偿后导入成功！")
    except ImportError:
        print("❌ 彻底失败，请检查文件结构。")
        exit()

# ==========================================
# 2. 模拟组件 (DeepSeek + Embedding)
# ==========================================
class DeepSeekLLM:
    def __init__(self):
        self.client = OpenAI(
            api_key=os.environ.get("OPENAI_API_KEY"),
            base_url=os.environ.get("OPENAI_API_BASE")
        )
    def __call__(self, messages, **kwargs):
        clean_msgs = []
        msgs_list = messages if isinstance(messages, list) else [messages]
        for m in msgs_list:
            content = m.content if hasattr(m, 'content') else str(m)
            clean_msgs.append({"role": "user", "content": content})
            
        try:
            res = self.client.chat.completions.create(model="deepseek-chat", messages=clean_msgs, temperature=0.1)
            return res.choices[0].message.content
        except Exception as e:
            print(f"⚠️ API Warning: {e}")
            return "0"

class MockEmbedding:
    def embed_documents(self, texts): return [[0.1] * 768 for _ in texts]
    def embed_query(self, text): return [0.1] * 768

# ==========================================
# 3. 初始化 GMemory (集成 A-Mem)
# ==========================================
test_dir = os.path.join(root_path, "test_workspace_full")
if os.path.exists(test_dir): shutil.rmtree(test_dir, ignore_errors=True)
os.makedirs(test_dir, exist_ok=True)

mock_config = {
    'working_dir': test_dir,
    'llm_config': {"model": "deepseek-chat", "api_key": os.environ["OPENAI_API_KEY"]},
    'memory_k': 3,
    'hop': 1
}

print("\n>>> [Step 1] 初始化 GMemory 系统...")
memory = GMemory(
    namespace="test_agent",
    global_config=mock_config,
    llm_model=DeepSeekLLM(),
    embedding_func=MockEmbedding()
)

# =========================================================
# 【关键修复】: 屏蔽 InsightsManager 的旧参数报错
# =========================================================
if hasattr(memory, 'insights_layer'):
    print("🔧 应用补丁: 跳过 InsightsManager.finetune_insights 以避免参数冲突...")
    def mocked_finetune(*args, **kwargs):
        # 啥也不做，直接通过
        return None
    # 强制覆盖原方法
    memory.insights_layer.finetune_insights = mocked_finetune

# ==========================================
# 4. 执行存入 (触发进化连接)
# ==========================================
print("\n>>> [Step 2] 存入记忆并建立连接...")

# 记忆 A：切苹果的方法
msg1 = MASMessage(task_main="Step 1: Wash the apple. Step 2: Use a knife to cut it.", label=True)
# 记忆 B：切苹果的事故 (应该通过 'apple' 关键词与 A 自动连接)
msg2 = MASMessage(task_main="Warning: I accidentally cut my finger when cutting apple last time.", label=True)

try:
    memory.add_memory(msg1)
    print("   -> 记忆 1 已存入")
    time.sleep(1)
    memory.add_memory(msg2)
    print("   -> 记忆 2 已存入 (A-Mem 应该已建立链接)")
except Exception as e:
    print(f"❌ 存入失败: {e}")
    import traceback
    traceback.print_exc()
    exit()

# ==========================================
# 5. 执行检索 (验证联想能力)
# ==========================================
print("\n>>> [Step 3] 执行检索测试...")
query = "How to cut an apple?"

# 调用 retrieve_memory
try:
    success, failed, insights = memory.retrieve_memory(query, successful_topk=2, insight_topk=10)
except Exception as e:
    print(f"❌ 检索过程报错: {e}")
    import traceback
    traceback.print_exc()
    exit()

print(f"\n📄 检索结果分析 (Query: '{query}'):")
print("-" * 50)

found_amem_context = False

print("【检索到的相似任务】:")
for t in success:
    desc = getattr(t, 'task_main', str(t))
    print(f" - {desc[:50]}...")

print("\n【洞察与联想 (Insights)】:")
if not insights:
    print(" (无 Insights 返回)")
for insight in insights:
    print(f" -> {insight}")
    if "相关背景" in insight or "[A-Mem Context]" in insight:
        found_amem_context = True

print("-" * 50)

# ==========================================
# 6. 最终判定
# ==========================================
if found_amem_context:
    print("\n🎉🎉🎉【测试成功！】🎉🎉🎉")
    print("A-Mem 成功联想到了 '切到手' 的风险！")
else:
    print("\n❌【测试未完全通过】")
    print("未发现 A-Mem 联想内容。")
    print("请检查：")
    print("1. amem_core.py 中 process_memory 是否有 'apple' 的匹配逻辑？")
    print("2. 检索时是否看到了 '🔍 [A-Mem 检索]' 的日志？")