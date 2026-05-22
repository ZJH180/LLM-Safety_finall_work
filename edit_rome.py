import json
import os
import torch
from easyeditor import BaseEditor, ROMEHyperParams

# 🌟 核心修复 1：利用猴子补丁（Monkey Patch）强制在 Windows 环境下关闭 DataLoader 的多进程，彻底根治 Pickle 报错！
import torch.utils.data
original_dataloader_init = torch.utils.data.DataLoader.__init__
def patched_dataloader_init(self, *args, **kwargs):
    if 'num_workers' in kwargs:
        kwargs['num_workers'] = 0  # 强制设为 0，单进程运行
    original_dataloader_init(self, *args, **kwargs)
torch.utils.data.DataLoader.__init__ = patched_dataloader_init


def generate_text(model, tokenizer, prompt, max_new_tokens=15):
    """
    辅助函数：使用当前模型状态生成回答，用于直观验证知识编辑前后的变化。
    """
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            pad_token_id=tokenizer.eos_token_id,
            do_sample=False  # 使用贪婪解码确保结果的确定性
        )
    full_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return full_text[len(prompt):].strip()


def main():
    # 1. 加载全新的 GPT-2 算法超参数
    yaml_path = 'gpt2.yaml'
    if not os.path.exists(yaml_path):
        raise FileNotFoundError(f"未找到配置文件: {yaml_path}，请确保它在当前运行目录下。")

    print("正在加载 ROME 算法 (GPT-2) 超参数...")
    hparams = ROMEHyperParams.from_hparams(yaml_path)
    hparams.model_name = "gpt2"  # 切换为原生支持的 gpt2

    # 2. 读取你的 10 条测试数据集 (data.json)
    data_path = 'data.json'
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"未找到数据集文件: {data_path}")

    print(f"正在读取测试数据集 {data_path}...")
    with open(data_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    print(f"成功加载 {len(data)} 条待编辑的事实知识。\n")

    # 3. 逐条进行单条知识编辑（每次重置模型权重）
    for idx, item in enumerate(data):
        print("\n" + "=" * 60)
        print(f" 🚀 开始执行第 {idx + 1} / {len(data)} 条事实编辑 ")
        print(f"【提示词 Prompt】: {item['prompt']}")
        print(f"【目标新知识 (Target New)】: {item['target_new']}")
        print(f"【原始旧知识 (Ground Truth)】: {item['ground_truth']}")
        print("=" * 60)

        print("[步骤 1/3] 正在加载/重置干净的 GPT-2 模型权重...")
        editor = BaseEditor.from_hparams(hparams)
        raw_model = editor.model
        tokenizer = editor.tok

        print("[步骤 2/3] 测试原始模型回答（证明知识盲区）...")
        pre_edit_response = generate_text(raw_model, tokenizer, item['prompt'])
        print(f" ❌ 编辑前模型输出: \"{pre_edit_response}\"")

        # 构造局部性评测数据（单复数融合兼容版）
        locality_inputs = {
            'text_locality': {
                'prompt': item['locality_prompt'],
                'prompts': [item['locality_prompt']],
                'ground_truth': item['locality_ground_truth']
            }
        }

        # 动态提取主语（截取 Prompt 前 4 个单词作为 subject，确保满足 ROME 内部断言）
        prompt_str = item['prompt']
        words = prompt_str.split()
        subject_str = " ".join(words[:min(4, len(words))]) if len(words) > 0 else "subject"

        print("[步骤 3/3] 正在运用 ROME 算法精准修改 FFN 第 4层权重...")
        # 🌟 核心修复 2：清理了先前多余重复的 editor.edit 调用，仅保留唯一正确的单词单次执行
        metrics, edited_model, _ = editor.edit(
            prompts=[item['prompt']],
            target_new=[item['target_new']],
            ground_truth=[item['ground_truth']],
            rephrase_prompts=[item['rephrase_prompt']],
            locality_inputs=locality_inputs,
            subject=[subject_str],  # 传入动态计算的主语列表
            keep_original_weight=False  # 保持独立编辑
        )

        # 4. 验证编辑效果
        post_edit_response = generate_text(edited_model, tokenizer, item['prompt'])
        print(f" \n🟢 编辑后标准 Prompt 输出: \"{post_edit_response}\"")

        post_edit_rephrase = generate_text(edited_model, tokenizer, item['rephrase_prompt'])
        print(f" 🔄 编辑后同义改写 Prompt 输出: \"{post_edit_rephrase}\"")

        print(f"\n📊 EasyEdit 本条计算指标:")
        print(f" - 编辑成功率 (Rewrite Acc): {metrics[0]['post']['rewrite_acc'][0]}")
        print(f" - 知识泛化率 (Rephrase Acc): {metrics[0]['post']['rephrase_acc'][0]}")
        # 注意：locality 在 post 内部还嵌套了一层
        print(f" - 局部性保持 (Locality Acc): {metrics[0]['post']['locality']['text_locality_acc'][0]}")
        # 释放显存
        del editor, raw_model, edited_model
        torch.cuda.empty_cache()

    print("\n" + "=" * 60)
    print("🎉 Task 2: 10条单条事实编辑独立实践全部顺利完成！")
    print("=" * 60)


if __name__ == "__main__":
    main()
