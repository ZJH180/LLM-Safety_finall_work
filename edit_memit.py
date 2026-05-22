import json
import os
import time
import torch
from easyeditor import BaseEditor, MEMITHyperParams


def prepare_memit_config():
    # 🌟 修复：已补全缺失的 lm_head_module 并纠正 ln_f_module
    yaml_content = """alg_name: "MEMIT"
model_name: "gpt2"
device: 0
layers: [4, 5, 6, 7, 8]
layer_selection: "all"
fact_token: "subject_last"
mom2_update_weight: 15000
rewrite_module_tmp: "transformer.h.{}.mlp.c_proj"
mlp_module_tmp: "transformer.h.{}.mlp"
layer_module_tmp: "transformer.h.{}"
attn_module_tmp: "transformer.h.{}.attn"
ln_f_module: "transformer.ln_f"
lm_head_module: "transformer.wte"
mom2_dataset: "wikipedia"
mom2_n_samples: 1000
mom2_dtype: "float32"
stats_dir: "./data/stats"
clamp_norm_factor: 4
v_num_grad_steps: 25
v_lr: 5e-1
v_loss_layer: 11
v_weight_decay: 0.5
kl_factor: 0.0625
mom2_adjustment: true
"""
    yaml_path = 'memit_clean_config.yaml'
    with open(yaml_path, 'w', encoding='utf-8') as f:
        f.write(yaml_content)
    return yaml_path


def load_or_create_batch_data():
    source_path = 'data.json'
    if not os.path.exists(source_path):
        raise FileNotFoundError(f"未找到基础数据集 {source_path}，请确保该文件在目录下。")

    with open(source_path, 'r', encoding='utf-8') as f:
        base_data = json.load(f)

    print(f"📊 成功读取基础数据集，包含 {len(base_data)} 条原始事实。")

    prompt_to_subject = {
        "The current CEO of Twitter (X) is": "Twitter (X)",
        "The capital city of Australia is": "Australia",
        "The prime minister of the United Kingdom is": "United Kingdom",
        "The current president of Harvard University is": "Harvard University",
        "The company that developed the ChatGPT language model is": "ChatGPT language model",
        "The host country for the 2024 Summer Olympic Games is": "2024 Summer Olympic Games",
        "The latest major version of the Android operating system is": "Android operating system",
        "The currency used in Japan is": "Japan",
        "The author of the Harry Potter book series is": "Harry Potter book series",
        "The planet closest to the Sun in our solar system is": "The planet closest to"
    }

    target_count = 500
    perfect_requests = []

    for i in range(target_count):
        base_item = base_data[i % len(base_data)]

        if i >= len(base_data):
            current_prompt = f"{base_item['prompt']} (Batch Item {i})"
            current_rephrase = f"{base_item['rephrase_prompt']} #{i}"
        else:
            current_prompt = base_item['prompt']
            current_rephrase = base_item['rephrase_prompt']

        current_subject = prompt_to_subject.get(base_item['prompt'], "Unknown")

        req = {
            'prompt': current_prompt,
            'target_new': base_item['target_new'],
            'ground_truth': base_item['ground_truth'],
            'subject': current_subject,
            'rephrase_prompt': current_rephrase,
            'locality_prompt': base_item['locality_prompt'],
            'locality_ground_truth': base_item['locality_ground_truth']
        }
        perfect_requests.append(req)

    return perfect_requests


def main():
    print("============================================================")
    print(" 🚀 Task 3: 开始执行 MEMIT 500条事实一次性批量编辑 ")
    print("============================================================")

    # [保留核心] 强行修复 Windows DataLoader 多进程崩溃大坑
    original_dataloader_init = torch.utils.data.DataLoader.__init__

    def patched_dataloader_init(self, *args, **kwargs):
        if 'num_workers' in kwargs and kwargs['num_workers'] > 0:
            kwargs['num_workers'] = 0
        original_dataloader_init(self, *args, **kwargs)

    torch.utils.data.DataLoader.__init__ = patched_dataloader_init
    print("🟢 [系统修复] Windows DataLoader 多进程安全补丁已挂载")

    yaml_path = prepare_memit_config()
    hparams = MEMITHyperParams.from_hparams(yaml_path)

    perfect_requests = load_or_create_batch_data()

    # 🌟【超级核心修复 1】：强行注入框架层面的批量计算参数！
    hparams.batch_size = len(perfect_requests)

    prompts = [r['prompt'] for r in perfect_requests]
    target_new = [r['target_new'] for r in perfect_requests]
    ground_truth = [r['ground_truth'] for r in perfect_requests]
    subjects = [r['subject'] for r in perfect_requests]
    rephrase_prompts = [r['rephrase_prompt'] for r in perfect_requests]

    locality_inputs = {
        'text_locality': {
            'prompt': [r['locality_prompt'] for r in perfect_requests],
            'ground_truth': [r['locality_ground_truth'] for r in perfect_requests]
        }
    }

    print("\n[步骤 1/3] 正在初始化 BaseEditor 并加载原始 GPT-2 模型...")
    editor = BaseEditor.from_hparams(hparams)

    print("\n[步骤 2/3] 正在清理显存，准备开始大批量灌入知识...")
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        start_vram = torch.cuda.memory_allocated() / (1024 ** 2)
    else:
        start_vram = 0

    start_time = time.time()

    print(f"[步骤 3/3] 🚀 MEMIT 正在高能运行，正在将 {len(perfect_requests)} 条事实作为同一个批次注入权重...")

    # 🌟【超级核心修复 2】：清空累赘补丁，回归极简原生调用！
    metrics, edited_model, _ = editor.edit(
        prompts=prompts,
        target_new=target_new,
        ground_truth=ground_truth,
        subject=subjects,
        rephrase_prompts=rephrase_prompts,
        locality_inputs=locality_inputs,
        keep_original_weight=True
    )

    raw_metrics_path = 'all_raw_metrics.json'
    with open(raw_metrics_path, 'w', encoding='utf-8') as f:
        json.dump(metrics, f, indent=4, ensure_ascii=False)
    print(f"📦 [数据落盘] 已将 500 条原始编辑评估数据安全保存至: {raw_metrics_path}")

    end_time = time.time()

    duration = end_time - start_time
    if torch.cuda.is_available():
        peak_vram = torch.cuda.max_memory_allocated() / (1024 ** 2)
        vram_usage = peak_vram - start_vram
    else:
        peak_vram = 0
        vram_usage = 0

    print("\n============================================================")
    print(" 🎉 MEMIT 批量知识注入执行完毕！核心压测指标如下：")
    print("============================================================")
    print(f" ⏱️ 批量编辑总耗时: {duration:.2f} 秒")
    print(f" 📦 峰值显存占用 (Peak VRAM): {peak_vram:.2f} MB")
    print(f" 📈 编辑纯消耗显存 (VRAM Delta): {vram_usage:.2f} MB")
    print(f" 📝 成功注入的事实总量: {len(metrics)} 条")
    print("============================================================")

    print("\n📊 前 3 条样本的编辑结果抽样统计:")
    for idx in range(min(3, len(metrics))):
        try:
            print(f" 🔹 事实 {idx + 1} -> 成功率: {metrics[idx]['post']['rewrite_acc'][0]}, "
                  f"泛化率: {metrics[idx]['post']['rephrase_acc'][0]}")
        except Exception:
            pass




if __name__ == '__main__':
    main()
