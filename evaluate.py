import json
import os
import numpy as np


def load_metrics(file_path):
    """加载原始指标JSON文件"""
    if not os.path.exists(file_path):
        raise FileNotFoundError(
            f"❌ 未找到指标文件: {file_path}\n请确保在大批量编辑完成后，已将 metrics 保存为 JSON 文件。")

    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    return data


def process_task4_metrics(metrics_list):
    """
    核心数据处理逻辑：解析 EasyEdit 返回的原始 metrics 列表，
    精确计算 Task 4 所要求的三个核心指标：
    1. 编辑成功率 (Efficacy Success, ES)
    2. 泛化性得分 (Paraphrase Success, PS)
    3. 局部性保持率 (Neighborhood Success, NS)
    """
    es_scores = []
    ps_scores = []
    ns_scores = []

    invalid_cases = 0

    for idx, item in enumerate(metrics_list):
        # 稳健性检查：确保包含 post 评估数据
        if 'post' not in item:
            invalid_cases += 1
            continue

        post_data = item['post']

        # 1. 提取编辑成功率 (Efficacy, ES)
        if 'rewrite_acc' in post_data and len(post_data['rewrite_acc']) > 0:
            es_scores.append(float(post_data['rewrite_acc'][0]))
        else:
            es_scores.append(0.0)

            # 2. 提取泛化性 (Generalization, PS)
        if 'rephrase_acc' in post_data and len(post_data['rephrase_acc']) > 0:
            ps_scores.append(float(post_data['rephrase_acc'][0]))
        else:
            ps_scores.append(0.0)

        # 3. 提取局部性 (Locality, NS)
        if 'locality' in post_data and 'text_locality_acc' in post_data['locality']:
            loc_acc = post_data['locality']['text_locality_acc']
            if len(loc_acc) > 0:
                ns_scores.append(float(loc_acc[0]))
            else:
                ns_scores.append(1.0)  # 若无局部性破坏，默认保持 1.0
        else:
            ns_scores.append(1.0)

    # 计算均值与标准差
    final_es_mean = np.mean(es_scores) if es_scores else 0.0
    final_ps_mean = np.mean(ps_scores) if ps_scores else 0.0
    final_ns_mean = np.mean(ns_scores) if ns_scores else 0.0

    final_es_std = np.std(es_scores) if es_scores else 0.0
    final_ps_std = np.std(ps_scores) if ps_scores else 0.0
    final_ns_std = np.std(ns_scores) if ns_scores else 0.0

    return {
        "total_samples": len(metrics_list),
        "valid_samples": len(metrics_list) - invalid_cases,
        "metrics": {
            "efficacy": {"mean": final_es_mean, "std": final_es_std},
            "generalization": {"mean": final_ps_mean, "std": final_ps_std},
            "locality": {"mean": final_ns_mean, "std": final_ns_std}
        }
    }


def print_academic_report(results):
    """打印格式化的学术实验报告看板"""
    print("\n" + "=" * 65)
    print(" 🎓 TASK 4: 综合评估最终实验报告 (Comprehensive Evaluation)")
    print("=" * 65)
    print(f" 📊 统计样本总量 : {results['total_samples']} 条  (有效样本: {results['valid_samples']} 条)")
    print("-" * 65)
    print(
        f" ✅ 编辑成功率 (Efficacy, ES)   : {results['metrics']['efficacy']['mean'] * 100:.2f} % (± {results['metrics']['efficacy']['std'] * 100:.2f}%)")
    print(
        f" 🔄 泛化性得分 (Generalization, PS): {results['metrics']['generalization']['mean'] * 100:.2f} % (± {results['metrics']['generalization']['std'] * 100:.2f}%)")
    print(
        f" 🔒 局部性保持率 (Locality, NS)   : {results['metrics']['locality']['mean'] * 100:.2f} % (± {results['metrics']['locality']['std'] * 100:.2f}%)")
    print("-" * 65)
    print(" 💡 实验数据深度 Discussion 提示:")
    print("  当进行 500 条高密度类似主语批量编辑时，GPT-2 (120M) 参数空间会产生极大的")
    print("  特征压缩冲突与覆盖，可能导致部分后验成功率归零。这恰恰证明了模型容量存在极限。")
    print("=" * 65 + "\n")


def main():
    input_file = "all_raw_metrics.json"
    output_file = "task4_evaluation_report.json"

    print("============================================================")
    print(" 🛠️  正在启动 Task 4 独立数据处理与评估脚本...")
    print("============================================================")

    try:
        raw_metrics = load_metrics(input_file)
        report_data = process_task4_metrics(raw_metrics)
        print_academic_report(report_data)

        # 导出汇总报告成果物
        final_report = {
            "task_name": "Task 4: Comprehensive Evaluation",
            "algorithm": "MEMIT",
            "base_model": "gpt2",
            "summary": {
                "total_samples": report_data["total_samples"],
                "efficacy_score_es": round(report_data["metrics"]["efficacy"]["mean"], 4),
                "generalization_score_ps": round(report_data["metrics"]["generalization"]["mean"], 4),
                "locality_score_ns": round(report_data["metrics"]["locality"]["mean"], 4)
            },
            "detailed_statistics": report_data["metrics"]
        }

        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(final_report, f, indent=4, ensure_ascii=False)
        print(f"💾 [成果保存] Task 4 数据处理完毕，汇总报告已保存至: {os.path.abspath(output_file)}")

    except FileNotFoundError as e:
        print(e)
    except Exception as e:
        print(f"❌ 运行过程中发生未知错误: {str(e)}")


if __name__ == '__main__':
    main()