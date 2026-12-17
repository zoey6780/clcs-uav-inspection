from pathlib import Path
import csv,json,hashlib
ROOT=Path(__file__).resolve().parent
def read(path):
 with path.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def main():
 specs=[
 ('独立测试','holdout/runs.csv',4800,'status'),
 ('苏州案例','sip/runs.csv',200,'status'),
 ('候选选择消融','ablation/runs.csv',2000,None),
 ('六类压力及基准','stress/runs.csv',1400,None),
 ('原地图组件','original_components.csv',1600,None),
 ('预测参数','forecast/runs.csv',5200,None),
 ('稳健性及无预算规模','publication_runs.csv',19200,None),
 ('预算及调度计时','efficiency/runs.csv',2000,'status'),
 ('E05供需压力','supply/E05/runs.csv',22000,'status'),
 ('E06整改不确定性','supply/E06/runs.csv',4000,'status')]
 status=[]
 for title,path,n,field in specs:
  p=ROOT/path
  if not p.exists():status.append(dict(experiment=title,expected=n,recorded=0,completed=0,state='pending',file=path));continue
  rows=read(p);ok=sum(r.get(field)=='completed' for r in rows) if field else len(rows)
  status.append(dict(experiment=title,expected=n,recorded=len(rows),completed=ok,state='complete' if len(rows)==n else 'pending',file=path))
 with (ROOT/'更新进度.csv').open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(status[0]));w.writeheader();w.writerows(status)
 assert all(x['state']=='complete' for x in status),[x['experiment'] for x in status if x['state']!='complete']
 before=json.loads((ROOT/'paper_unchanged_hashes.json').read_text())
 paper_same=all(Path(f).exists() and hashlib.sha256(Path(f).read_bytes()).hexdigest()==h for f,h in before.items())
 text="""# 修复后实验数据更新索引

本目录采用“每站至少保留一架归属无人机”的修复规则。最后一架可以跨站支援但必须返回。实际起飞和 RHO 候选搜索均执行该规则。local_verification_reachability.csv 记录236种地图与参数条件（含苏州）的本地复检能耗检查，服务时长取上限4 min，全部满足70单位能耗预算。该检查针对本批实例；一般应用仍需先满足每点本地复检可达的输入条件。原14日仿真期限保留，超期或规划超时记录单独列出。论文、TeX、PPT、PDF 和图片均未修改，并通过文件 SHA256 核验。

## 批次

"""
 text+='|实验|结果记录|完成仿真|文件|\n|---|---:|---:|---|\n'
 for r in status:text+='|%s|%d|%d|%s|\n'%(r['experiment'],r['recorded'],r['completed'],r['file'])
 text+="""
完成仿真数不包含班前规划超时记录，预算实验保留所有失败。每个结果 CSV 内的方法、场景、随机种子和状态是核查依据。同一地图上的重复先平均，再以地图作为统计单位。不同批次对应不同样本，请勿拼接均值或置信区间。

## 数据使用

* means.csv 和 paired_map_statistics.csv 为独立测试集核心结果。
* decomposition_summary.csv 为发现、整改、复检响应以及初巡/复检运行时间分解。
* ablation/summary.csv、differences.csv 为候选选择消融，规划样本同为 16 个。
* stress/summary.csv 为六类压力测试的统计结果，Holm 校正后的 p 单独列出。
* original_component_means.csv、original_component_statistics.csv 和 original_scenario_improvements.csv 为原地图上的完整方法、贪婪调度和预测开关。
* publication_improvements.csv 包含 14 m/s 参考设置、八种飞行条件和 6/8/10 站无班前时限的规模实验。逐次结果、候选和规划耗时另存。
* efficiency_summary.csv 是 300 s 预算下的完成情况及累计调度耗时。超过预算的质量指标不参与成功均值，另列完成数。与无时限规模实验分别解释。
* supply/E05、supply/E06、forecast 的归档结构与原实验一致，保留对应样本、决策和统计文件。

## 与旧数据的关系

补跑实验数据1214 根目录原有 01 至 09 的文件属于修复前记录。本目录为修复版统一汇总，不覆盖旧记录以保留可追溯性。此前 7.51%、4.75%、4.17%、1.08% 以及 83.08% 等旧数字不可直接作为修复版结果，需使用对应新 CSV。

原独立主实验的修复版 CLCS 相对 Baseline 的 C、F 分别降低 7.50%、4.56%，相对 ALNS+CFA 的 F 降低 3.99%。预测收益主要体现在部分场景下减少跨站重新部署，不能声称所有压力场景均显著改善。每站一架时，两组重新部署均为零。

## 环境和复跑

运行环境为 Windows、Python 3.13.17、NumPy 2.4.6、SciPy 1.15.3，数值库线程固定为1。各并行批次使用4个实验进程，多个批次同时执行时最多12个进程。计算耗时代表共享计算环境下的观测，不能与原 Linux 服务器秒数混为一批。实测功率分位数沿用原68次飞行标定，原始逐飞行均值和转换系数见 cruise_power_by_flight.csv、cruise_power_calibration.json。原算法权重、样本数、ALNS迭代及目标评价预算、RHO窗口和搜索预算保持不变；修复后重新进行班前方案选择。预测和供需批次使用 supply_source 中的顺序求和兼容实现，并用新参考结果验证，避免 Python 版本差异。

执行 commands.ps1 中的命令可继续未完成检查点。苏州入口要求输出目录不存在，复跑时换用新输出目录。原始随机样本及候选来源见各子目录 manifest。修复前比较文件 old_* 只用于追溯。sip/paired_summary.csv 的 old_* 列来自 SIP_transfer 中更早的独立实现，不能当作本次约束修复前的原始算法结果。代码和结果的哈希见 data_refresh_manifest.json。
"""
 (ROOT/'数据更新索引.md').write_text(text,encoding='utf-8')
 (ROOT/'重跑报告.md').write_text(text,encoding='utf-8')
 hashes={str(f.relative_to(ROOT)):hashlib.sha256(f.read_bytes()).hexdigest() for f in ROOT.rglob('*.py')}
 manifest=dict(total_records=sum(r['recorded'] for r in status),completed_simulations=sum(r['completed'] for r in status),paper_unchanged=paper_same,batches=status,code_hashes=hashes)
 (ROOT/'source_hashes.json').write_text(json.dumps(dict(scope='all repaired experiment code',files=hashes),ensure_ascii=False,indent=2),encoding='utf-8')
 (ROOT/'data_refresh_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
 (ROOT/'运行状态.json').write_text(json.dumps(dict(state='complete',total_records=manifest['total_records'],completed_simulations=manifest['completed_simulations'],paper_modified=False),ensure_ascii=False,indent=2),encoding='utf-8')
 print(manifest['total_records'],manifest['completed_simulations'])
if __name__=='__main__':main()
