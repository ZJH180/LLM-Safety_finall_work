# baseline.py
import json
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from modelscope import snapshot_download  # 引入国内魔搭社区高速下载器


def run_baseline():
    # 2023 黄金环境完全兼容的 Qwen 1.8B 模型标识
    model_id = "qwen/Qwen-1_8B-Chat"

    print(f"正在通过国内魔搭镜像源，极速安全下载/加载模型: {model_id}...")
    # 自动下载到本地缓存，并返回本地绝对路径
    model_dir = snapshot_download(model_id)
    print(f"模型已成功缓存至本地路径: {model_dir}")

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # 从本地路径加载，彻底绝缘任何网络404或连接超时报错
    tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_dir,
        device_map="auto",
        torch_dtype=torch.float16 if device == "cuda" else torch.float32,
        trust_remote_code=True
    ).eval()

    # 读取自定义的 10 条数据
    with open("data.json", "r", encoding="utf-8") as f:
        dataset = json.load(f)

    # 定义强大的单条核心词约束 System Prompt
    system_prompt = (
        "You are a strict factual QA assistant. "
        "Answer the given prompt with EXACTLY ONE entity name, word, or phrase. "
        "Do not write full sentences. Do not include any explanations or punctuation. "
        "Just output the direct answer."
    )

    print("\n=== 开始 Task 1: Baseline 测试 (包含单字/单词强约束) ===")
    for i, item in enumerate(dataset):
        prompt = item["prompt"]

        # 针对 Chat 模型，使用官方内置的 make_info 构建多轮对话格式（对齐2023版 transformers API）
        # 将结构化的系统提示词与输入提示词拼接在一起
        full_query = f"<|im_start|>system\n{system_prompt}<|im_end|>\n<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"

        inputs = tokenizer(full_query, return_tensors="pt").to(device)

        # 让模型生成回答
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=8,  # 一个词通常在 1-5 个 Token 以内，调小该值能更有效阻断续写
                pad_token_id=tokenizer.eos_token_id,
                do_sample=False,  # 采用贪婪解码，确保输出最确定、最具确定性的单条实体名
                temperature=1.0  # 避免低版本 transformers 的冲突报错
            )

        # 截取 Assistant 吐出的纯净回答部分
        response = tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True).strip()

        # 清理可能残留的换行或标点
        clean_response = response.replace(".", "").replace("\n", "").strip()

        print(f"\n[数据 {i + 1}] 提示词: {prompt}")
        print(f"  -> 原始模型回答: {clean_response} (预期旧常识: {item['ground_truth']})")


if __name__ == "__main__":
    run_baseline()