# CLCS 无人机闭环巡检实验

本仓库保存采用“每站至少保留一架归属无人机”约束后的实验代码和数据。请从 [数据更新索引](experiments/数据更新索引.md) 开始阅读。

最新版本包含 62,400 条实验记录，其中 62,220 条完成仿真、180 条班前规划超时。超时数据完整保留。论文原文件未包含在本仓库。

## 建议读取顺序

1. [实验与版本索引](experiments/数据更新索引.md)
2. [独立测试均值](experiments/means.csv)
3. [时间和运行时间分解](experiments/decomposition_summary.csv)
4. [候选方案消融](experiments/ablation/summary.csv)
5. [预测压力测试统计](experiments/stress/summary.csv)
6. [飞行条件与规模改善](experiments/publication_improvements.csv)
7. [供需压力配对统计](experiments/supply/E05/significance.csv)
8. [原始代码](experiments/source)和[运行入口](experiments/commands.ps1)

## 大文件

超过20 MiB的CSV采用无损 gzip 压缩，其余文件保留原格式。FILE_INVENTORY.csv 逐一记录原路径、仓库路径、原大小和原内容 SHA256。压缩数据需解压为同名CSV再使用依赖这些路径的分析脚本。网页阅读优先使用上面的汇总CSV，GitHub连接不保证自动读取大型或压缩文件。

使用 Python 将全部CSV恢复到原位置：

    python restore_csv.py

## 复现

使用 Python 3.13，并安装 experiments/requirements.txt 中的依赖。运行 experiments/commands.ps1 前，将其中机器专用的 PYTHONPATH 行换成适合本机的依赖环境，或在已安装依赖时省略。程序会创建新的 replay 目录，保留已归档结果。不同系统和墙钟预算可能导致小幅数值差异。

## 给另一账号的读取提示

请读取本仓库README和 experiments/数据更新索引.md，以修复后的数据为准。先阅读汇总CSV，再按问题查找代码或逐次记录。不要将旧版01至09批次的结果与本修复版本混用。不要将规划超时记录作为成功仿真计算均值。

本仓库保留研究资料的原有权利和第三方数据来源说明，未额外授予开源许可。SIP_transfer.zip 保留输入实验包的原始内容。研究结果及限制见数据索引。
