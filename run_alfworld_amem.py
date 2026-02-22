import os
import sys
import json
import glob
import warnings
# 过滤掉 Gym 的过期警告
warnings.filterwarnings("ignore", category=UserWarning, module='gym')

import gym 
import textworld.gym
from alfworld.agents.environment.alfred_tw_env import AlfredTWEnv
from mas.common import MASMessage
from mas.memory.mas_memory.GMemory import GMemory
from openai import OpenAI

# ================= 1. 路径与环境配置 =================
DATA_ROOT = "/mnt/e/dissertation_code/data/alfworld"
os.environ["ALFWORLD_DATA"] = DATA_ROOT
os.environ["OPENAI_API_BASE"] = "https://api.deepseek.com"
os.environ["OPENAI_API_KEY"] = "sk-54af77d486b24997bab13355db70197b"

root_path = os.path.dirname(os.path.abspath(__file__))
if root_path not in sys.path: sys.path.insert(0, root_path)
work_dir = os.path.join(root_path, "experiment_alfworld")
if not os.path.exists(work_dir): os.makedirs(work_dir)

# ================= 2. 辅助类 =================
class DeepSeekLLM:
    def __init__(self):
        self.client = OpenAI(api_key=os.environ["OPENAI_API_KEY"], base_url=os.environ["OPENAI_API_BASE"])
    def __call__(self, messages, **kwargs):
        try:
            msgs = [{"role": m.role if hasattr(m, 'role') else "user", "content": m.content if hasattr(m, 'content') else str(m)} for m in (messages if isinstance(messages, list) else [messages])]
            return self.client.chat.completions.create(model="deepseek-chat", messages=msgs, temperature=0.1).choices[0].message.content
        except: return "wait"

class MockEmbedding:
    def embed_documents(self, texts): return [[0.1]*768 for _ in texts]
    def embed_query(self, text): return [0.1]*768

# ================= 3. 核心逻辑 =================
def run_experiment():
    print(">>> 1. 初始化 GMemory...")
    llm = DeepSeekLLM()
    memory_config = {'working_dir': work_dir, 'llm_config': {"model": "deepseek-chat", "api_key": os.environ["OPENAI_API_KEY"]}, 'memory_k': 3, 'hop': 1, 'start_insights_threshold': 999}
    memory = GMemory("alfworld_agent", memory_config, llm, MockEmbedding())

    print(">>> 2. 准备 ALFWorld 环境...")
    
    # 手动搜索游戏文件
    search_pattern = os.path.join(DATA_ROOT, "json_2.1.1", "train", "**", "game.tw-pddl")
    found_games = glob.glob(search_pattern, recursive=True)
    if not found_games:
        print(f"❌ 错误：在 {search_pattern} 没找到游戏文件！")
        return
    
    first_game_file = found_games[0]
    print(f"✅ 锁定游戏文件: {first_game_file}")

    # --- 终极配置字典 ---
    config = {
        'dataset': {'data_path': DATA_ROOT, 'eval_id_data_path': None, 'num_train_games': 1, 'num_eval_games': 1},
        'env': {
            'type': 'AlfredTWEnv', 'regen_game_files': False, 'task_types': [1,2,3,4,5,6], 
            'expert_timeout_steps': 150, 
            'expert_type': 'none', # 关闭专家
            'goal_desc_human_anns_prob': 0.0, 'goal_desc_human_anns_probs': 0.0,
            'domain_randomization': False, 'domain_randomization_prob': 0.0, 'scene_randomization': False,
            'rejuvenate_fact_partitions': False, 'use_hybrids': False, 'hybrids': {}, 'batch_size': 1
        },
        'general': {'training_method': 'dqn', 'save_path': work_dir, 'observation_pool_capacity': 3, 'hide_init_receptacles': False},
        'rl': {'training': {'max_nb_steps_per_episode': 50}},
        'dagger': {'training': {'max_nb_steps_per_episode': 50, 'batch_size': 1}},
        'controller': {'type': 'oracle', 'load_receps': True, 'debug': False},
        'dag': {'policy': 'linear'}, 'mask': {'type': 'analysis'},
    }

    try:
        loader = AlfredTWEnv(config, train_eval="train")
        loader.game_files = [first_game_file]
        loader.num_games = 1
        
        print("   -> 正在初始化环境 (Mode: DQN)...")
        returned_obj = loader.init_env(batch_size=1) 
        
        if hasattr(returned_obj, "reset"): env = returned_obj
        elif hasattr(loader, "env") and hasattr(loader.env, "reset"): env = loader.env
        elif hasattr(returned_obj, "env") and hasattr(returned_obj.env, "reset"): env = returned_obj.env
        else:
            print(f"❌ 严重错误: 无法找到 Gym 环境对象！")
            return

    except Exception as e:
        print(f"❌ 环境加载崩溃: {e}")
        import traceback
        traceback.print_exc()
        return

    print("\n>>> 3. 开始交互循环")
    try:
        obs_res = env.reset()
        
        # 兼容 Gym 返回 (obs, info)
        if isinstance(obs_res, tuple) and len(obs_res) == 2 and isinstance(obs_res[1], dict):
            obs, info = obs_res
        else:
            obs = obs_res
        
        # 处理 Batch 维度
        if isinstance(obs, (list, tuple)): obs = obs[0]
        if isinstance(obs, (list, tuple)): obs = obs[0] # 双重保险
        
        # 【核心优化 1】正确提取任务目标
        # 优先尝试从 loader 获取（最准），如果不行再从 obs 解析
        try:
            task_desc = loader.get_goal()[0]
        except:
            # 如果 loader 拿不到，尝试从 obs 的最后一行拿（ALFWorld 惯例）
            # 或者先用 "Follow the instructions" 让 LLM 自己去 obs 里找
            task_desc = "Interact with the environment to complete the task."
            # 如果 obs 里包含 'Your task is to:', 则尝试提取
            if "Your task is to:" in str(obs):
                for line in str(obs).split('\n'):
                    if "Your task is to:" in line:
                        task_desc = line.strip()
                        break

        print(f"🚀 任务目标: {task_desc}")
        print(f"👁️ 初始观察: {str(obs)[:150]}...") 

    except Exception as e:
        print(f"❌ Reset 失败: {e}")
        import traceback
        traceback.print_exc()
        return

    trajectory = []
    for step in range(1, 15):
        # A-Mem 检索
        query = f"Goal: {task_desc}. Obs: {obs}"
        _, _, insights = memory.retrieve_memory(query, successful_topk=2, insight_topk=3)
        insight_str = "\n".join([f"- {i}" for i in (insights or [])])
        if insights: print(f"💡 [A-Mem] 联想: {insights[0][:40]}...")

        # DeepSeek 决策 (Prompt 优化)
        prompt = f"""
You are an intelligent agent playing a text-based game.
Your Goal: {task_desc}

[Memory / Tips]:
{insight_str if insight_str else "No prior memory."}

[Current Observation]:
{obs}

[Recent History]:
{trajectory[-3:]}

COMMAND FORMAT: 
- Actions: 'go to <obj>', 'open <obj>', 'take <obj>', 'put <obj> in/on <obj>', 'use <obj>'
- Keep it simple. Example: 'go to drawer 1', 'open drawer 1'.

Respond with ONLY the next action command.
"""
        action = llm(prompt).strip().split('\n')[0].replace("`", "").strip()
        print(f"Step {step} | Action: {action}")
        
        try:
            res = env.step([action])
            if len(res) == 4: obs_new, reward, done, info = res
            else: obs_new, reward, done, info = res[0], res[1], res[2], {}
            
            # 解包
            obs_raw = obs_new[0] if isinstance(obs_new, (list, tuple)) else obs_new
            reward = reward[0] if isinstance(reward, (list, tuple)) else reward
            done = done[0] if isinstance(done, (list, tuple)) else done
            
            # 【核心优化 2】打印环境反馈，方便调试
            # 清理掉多余换行，只显示有效信息
            clean_feedback = str(obs_raw).strip().replace('\n', ' ')
            if len(clean_feedback) > 100: clean_feedback = clean_feedback[:100] + "..."
            print(f"   👉 环境反馈: {clean_feedback}")
            
            # 更新状态
            obs = obs_raw
            trajectory.append(f"Act: {action} -> Obs: {clean_feedback}")
            
            if done:
                print(f"🏁 游戏结束! 结果: {'🎉 成功' if reward else '💀 失败'}")
                break
        except Exception as e:
            print(f"⚠️ 动作执行错误: {e}")
            break

    print(">>> 存储经验...")
    memory.add_memory(MASMessage(task_main=f"Task: {task_desc}\nLogs:\n" + "\n".join(trajectory), label=True))
    print("✨ 运行完成")

if __name__ == "__main__":
    run_experiment()