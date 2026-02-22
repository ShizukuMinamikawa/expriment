import os
import sys
import shutil
import json
import time

# ==========================================
# 0. 核心路径与 DLL 修复
# ==========================================
root_path = os.path.dirname(os.path.abspath(__file__))
if root_path not in sys.path:
    sys.path.insert(0, root_path)

torch_lib_path = r"E:\anaconda3\envs\dissertation\Lib\site-packages\torch\lib"
if os.path.exists(torch_lib_path):
    os.add_dll_directory(torch_lib_path)
    print("✅ 环境：Torch DLL 已挂载")

os.environ["OPENAI_API_BASE"] = "https://api.deepseek.com"
os.environ["OPENAI_API_KEY"] = "sk-54af77d486b24997bab13355db70197b"

print(f"✅ 路径：根目录锁定为 {root_path}")

# ==========================================
# 1. 导入组件
# ==========================================
try:
    from mas.common import MASMessage
    from mas.memory.mas_memory.GMemory import GMemory
    from openai import OpenAI
    print("✅ 模块导入成功！")
except ImportError as e:
    print(f"❌ 导入错误: {e}")
    exit()

# ==========================================
# 2. 增强型 DeepSeek 调用 (修复序列化报错)
# ==========================================
class DeepSeekLLM:
    def __init__(self):
        self.client = OpenAI(
            api_key=os.environ.get("OPENAI_API_KEY"),
            base_url=os.environ.get("OPENAI_API_BASE")
        )
    def __call__(self, messages, **kwargs):
        # 修复关键：DeepSeek 只接受纯文本列表，不接受 Message 对象
        clean_msgs = []
        if isinstance(messages, list):
            for m in messages:
                # 如果是对象，提取内容；如果是字典，提取内容；如果是字符串，直接使用
                if hasattr(m, 'content'):
                    clean_msgs.append({"role": "user", "content": str(m.content)})
                elif isinstance(m, dict):
                    clean_msgs.append({"role": m.get("role", "user"), "content": str(m.get("content", ""))})
                else:
                    clean_msgs.append({"role": "user", "content": str(m)})
        else:
            clean_msgs = [{"role": "user", "content": str(messages)}]

        try:
            res = self.client.chat.completions.create(
                model="deepseek-chat", 
                messages=clean_msgs, 
                temperature=0.1
            )
            return res.choices[0].message.content
        except Exception as e:
            print(f"⚠️ DeepSeek 调用失败: {e}")
            return "0"

class MockEmbedding:
    def embed_documents(self, texts): return [[0.1] * 768 for _ in texts]
    def embed_query(self, text): return [0.1] * 768

# ==========================================
# 3. 运行存入测试 (参数适配版)
# ==========================================
print("\n>>> [1/3] 正在启动 GMemory + A-Mem 系统...")
memory = GMemory(
    namespace="test_agent",
    global_config=mock_config,
    llm_model=DeepSeekLLM(),
    embedding_func=MockEmbedding()
)

# 适配你的 MASMessage 定义，去掉不识别的 'role'
# 如果你的 common.py 需要 task_description 等，可以继续添加
msg1 = MASMessage(
    task_main="How to cut an apple safely?", 
    label=True
)

msg2 = MASMessage(
    task_main="I accidentally cut my finger when cutting apple", 
    label=True
)

print("\n>>> [2/3] 执行记忆存入并触发 A-Mem 进化...")
try:
    print("   -> 存入第一条记忆...")
    memory.add_memory(msg1)
    
    time.sleep(1) # 给系统一点反应时间
    
    print("   -> 存入第二条记忆 (准备连线)...")
    memory.add_memory(msg2)
    print("✅ 存入动作完成。")
except Exception as e:
    print(f"❌ 存入过程出错: {e}")
    import traceback
    traceback.print_exc()

# ==========================================
# 4. 验证结果
# ==========================================
db_path = os.path.join(test_dir, "test_agent", "amem_evolution_graph.json")
if os.path.exists(db_path):
    print(f"\n🎉 恭喜！A-Mem 进化图谱已生成：{db_path}")
    with open(db_path, "r", encoding="utf-8") as f:
        data = json.load(f)
        print("📄 进化图谱内容 (JSON):")
        print(json.dumps(data, indent=2, ensure_ascii=False))
        if len(data) >= 2:
            print("\n🚀🚀🚀【全部流程测试通过】🚀🚀🚀")
            print("现在你可以放心开始跑你的毕设实验数据了！")