# RespDB 1.0.1 核验记录

**状态**　下载和只读计数已完成。遇到目录差异，已停止真实数据处理。真实波形审查、患者交集验证、方向确认、训练、校准、开关和最终评估均未运行。

[数据记录](https://www.fdr.uni-hamburg.de/record/17691) · [随附说明](https://www.fdr.uni-hamburg.de/record/17691/files/README.md?download=1) · [关系图](https://www.fdr.uni-hamburg.de/record/17691/files/entity-relationship-diagram.png?download=1) · [示例波形](https://www.fdr.uni-hamburg.de/record/17691/files/example_signal.png?download=1)

文件为 `open_access_rpm_signals_master.db`，实测 613,515,264 字节，MD5 为 `3cca57d393d5be55d803db70ade9c5b5`，与数据页一致。计算通过只读连接执行。没有改动数据库。

| 口径 | 患者数 | 信号数 |
|---|---:|---:|
| 官方目录与附件说明 | 419 | 2,510 |
| 实库患者表和信号表 | 418 | 2,511 |
| 未损坏且被分配至官方训练集 | 215 | 1,262 |
| 未损坏且被分配至官方验证集 | 84 | 514 |
| 未损坏且被分配至官方测试集 | 117 | 726 |

按模态汇总，4DCT 有 482 条，CBCT 有 251 条，LINAC 有 1,778 条。实库 8 条损坏记录仍然有官方分组，训练、验证和测试分别为 3、2、3 条。另有一条未分组的非损坏 4DCT 记录。按[官方读取代码](https://github.com/IPMI-ICNS-UKE/respiratory-signal-database/blob/7ee6db07e1623d296caecf054b8fa5a7be86d636/resp_db/client.py)的条件计数，共 2,502 条有效记录。分组人数之和 416 不能替代交集检查。未假定原始数目差异的原因。

## 可复核的查询

在 `sqlite3 -readonly PATH` 中运行以下只读查询。项目不调用会尝试建表的第三方客户端。

```sql
PRAGMA query_only=ON;
SELECT count(*) FROM patient;
SELECT count(*), count(DISTINCT hash), sum(is_corrupted) FROM signal;
SELECT d.[set], s.is_corrupted, count(*), count(DISTINCT r.patient_id)
FROM signal AS s
JOIN researchnumber AS r ON r.id = s.research_number_id
LEFT JOIN deeplearningdataset AS d
  ON s.id = d.signal_id AND d.project = 'short-term-prediction'
GROUP BY d.[set], s.is_corrupted;
```

实库共 12 张表。核心表见下表，字段依据官方 ERD 和[模型定义](https://github.com/IPMI-ICNS-UKE/respiratory-signal-database/blob/7ee6db07e1623d296caecf054b8fa5a7be86d636/resp_db/sql.py)，并非完整的实库字段审查。

| 表 | 官方核心字段 |
|---|---|
| `patient` | id, origin |
| `researchnumber` | id, patient_id |
| `signal` | id, research_number_id, modality, fraction, acquisition_date, is_corrupted, df_signal, length_secs, hash |
| `respiratorystats` | id, length_secs, mean_period_secs, mean_span_cm, number_cycles, preprocessed, signal_id, std_period_secs, std_span_cm |
| `deeplearningdataset` | id, project, set, signal_id |

另外七张实际表为 `binshifting`、`dosemod`、`gatinglimits`、`phasebins`、`respiratorymotionpredictioncurve`、`respiratorymotionpredictionresults`、`respphase`。不把已有预测、门限或全段统计作为特征。

## 单位、正方向和许可

[读取示例](https://github.com/IPMI-ICNS-UKE/respiratory-signal-database/blob/7ee6db07e1623d296caecf054b8fa5a7be86d636/scripts/dataloader.py) 明示时间单位为秒、振幅为厘米，分析转换成毫米。设备测量胸壁标记块的前后向位移。一般 [RPM 相位说明](https://pmc.ncbi.nlm.nih.gov/articles/PMC3360690/) 不能证明该发布文件的正方向。务必检查训练记录所含的相位与标记含义，寻找独立证据。不能凭波形形状或测试指标选择方向。

[数据页](https://doi.org/10.25592/uhhfdm.17691) 对文件列 CC BY 4.0，附件和 GitHub README 均列 MIT。此处记录两种说法。数据与权重不在项目中再分发。

确认目录差异的处理方式后才可继续只读审查。若发现患者交叉，立即停止并报告。不得悄悄把患者重分组或移除。数据页与论文的口径另见 [PLAN.md](../PLAN.md)。
