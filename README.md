# 大模型批量知识编辑与综合评估

本仓储专门针对大语言模型（LLM）的知识编辑任务设计，集成了大批量知识注入、多进程 Windows 安全修复、计算开销压测以及学术级指标后验评估功能。

# 项目目录结构
.
├── data.json                   # 包含 10 条真实世界更新事实的基础测试集
├── baseline.py                 # 模型未编辑知识前的预测
├── edit_rome.py                # 执行单条知识编辑
├── edit_memit.py               # 执行 MEMIT 500条大批量知识编辑
├── evaluate.py                 # 综合评估数据处理分析脚本
├── requirements.txt            # 项目环境依赖配置文件
├── all_raw_metrics.json        # 原始字典数据
├── output                      # 目录存放核心脚本的控制台输出结果
└── task4_evaluation_report.json # 最终评估汇总成果报告


# 创建并激活环境
conda create -n llm_editing python=3.9 -y
conda activate llm_editing

# 依照 requirements.txt 安装核心依赖
pip install -r requirements.txt

# 执行单条知识编辑
python edit_rome.py

# 执行大批量知识编辑
python edit_memit.py

# 评估汇总结果
python evaluate.py

