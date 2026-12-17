# Phase P4 结果汇总与分析（Zero-Shot：E1 Qwen3.8-27B / E2 Lingshu-7B / E3 Lingshu-32B）

> 说明：本文件仅含聚合指标与匿名化的代表性案例描述（不使用用例编号或患者信息）。完整指标见 `handoff/04_zeroshot.md`；逐例输出仅保留在服务器本地 `runs/`，未入库。

## 1. 结果总览

冻结划分：`split_v1`（SHA-256 `1637a14e...0597f2`，train 54 / val 14 / test 23）。精度：E1 Qwen3.8-27B 与 E3 Lingshu-32B 统一 `MODE=fp8 MEM_UTIL=0.65`（GPU 4），E2 Lingshu-7B 为 `MODE=bf16 MEM_UTIL=0.55`；均本地 loopback 离线推理，`max_tokens=4096`。

| 模型 | Test JSON 合法率 | Test Macro-F1 [95% CI] | Test Micro-F1 [95% CI] | Polyp P/R/F1 | 其他主病灶召回 | Findings / Impression ROUGE-L | 平均延迟 | 峰值 vLLM 显存 |
|---|---|---|---|---|---|---|---|---|
| E1 Qwen3.8-27B | 23/23 (100%) | 0.158 [0.088, 0.305] | 0.324 [0.133, 0.476] | 0.857 / 0.500 / 0.632 | 全部 0 | 0.147 / 0.188 | 28.8 s | 55.6 GiB |
| E2 Lingshu-7B | 22/23 (95.65%) | 0.077 [0.000, 0.205] | 0.133 [0.000, 0.286] | 1.000 / 0.182 / 0.308 | 全部 0 | 0.008 / 0.129 | 12.6 s | 48.2 GiB |
| E3 Lingshu-32B | 23/23 (100%) | 0.094 [0.000, 0.222] | 0.176 [0.057, 0.333] | 0.750 / 0.250 / 0.375 | 全部 0 | 0.176 / 0.264 | 32.0 s | 55.7 GiB |

- 主病灶 5 类（polyp / hemorrhoid / diverticulum / erosion / scar）中仅 polyp 有非零 F1；hemorrhoid、diverticulum、erosion 在三模型 test 上召回均为 0；scar test 支持数为 0。
- Val（14 例）上 E1 默认配置 14/14 合法、E3 14/14 合法；E2 默认仅 12/14（2 例 `size_mm` 输出字符串 `"10"`），在 val 上验证 `--guided-json` 后 14/14，故锁定 E2 使用 `--guided-json`；但 test 中 E2 仍有 1/23 出现同类 schema 失败（95.65%）。
- 探索类（ulcer / inflammation）test：E1 有少量假阳性（ulcer 2 FP；inflammation 1 FP、3 FN），E2/E3 均无 TP、仅漏检；任意提及（any-mention）次要分析与主指标基本一致。

## 2. 代表性案例（匿名化，均来自 test，仅引用模型生成文本与参考标签类别）

**例 A（8 帧，参考标签：polyp + hemorrhoid）— 三模型均检出息肉，但定位/计数与文本差异明显**
- E1 Qwen3.8-27B：1 个 definite polyp（未给解剖部位）；findings 描述“分叶状隆起性病变（息肉）、表面脑回样结构”，impression 为“结肠多发息肉（主要表现为一枚分叶状腺瘤样息肉）”。
- E2 Lingshu-7B：1 个 definite polyp，定位“升结肠”，证据帧引用 8 帧；findings 仅一句“升结肠可见一管状腺瘤样息肉，降结肠未见异常。”，impression“升结肠管状腺瘤样息肉，需进一步病理检查。”
- E3 Lingshu-32B：2 个 definite polyp，分别定位“升结肠”和“横结肠”；findings/impression 简洁，描述两枚息肉并称其他部位未见异常。
- 解读：三者在“是否存在息肉”上一致，但病灶计数/部位/组织学措辞不同；参考仅记录“息肉 + 内痔”，三模型均未报痔。

**例 B（8 帧，参考标签：polyp + hemorrhoid + colitis）— 检出行为分化**
- E1：检出 definite polyp（TP）并额外报 definite ulcer（FP）。
- E2：检出 definite polyp，但 `endoscopic_findings` 与 `visual_impression` 均为空字符串。
- E3：未检出任何病灶，输出“结肠各段黏膜光滑……未见明显异常”（FN）。
- 解读：同一病例上三者差异大；E1 在检出息肉同时对溃疡过度诊断；E2 结构化字段稀疏；E3 漏检。

**例 C（8 帧，参考标签：结肠多发息肉 + 内镜下息肉切除 + 内痔）— 三模型全部漏检**
- E1：lesions 为空，impression 为“黏膜大体正常，未见明确新生物或溃疡性病变”。
- E2：lesions 为空，findings 为空，impression“未发现明显异常”。
- E3：lesions 为空，findings/impression 均为“未见明显病变/未见明显异常”。
- 解读：参考标签来自完整内镜报告与结构化字段（含“息肉切除”操作记录），而模型仅看到 6–12 张抽帧关键帧，部分息肉可能在未抽取帧或已切除画面中，反映**标签可观测性不一致**（见下节分析）。

**例 D（schema 失败案例，E2）— 输出格式合规性问题**
- E2 有 1 例连续 3 次尝试均输出 `"size_mm": "10"`（字符串而非 number/null），未写出合法 visual report；即使在 val 上 `--guided-json` 已验证 14/14 通过，test 中仍发生，说明当前 vLLM 0.35 对旧版 `guided_json` 字段未严格约束输出。

## 3. 结果分析

1. **任务定义与标签来源造成的结构性差距**：本任务的金标准标签来自厂商报告的 `镜下诊断` 与结构化字段（由医生在完整检查后给出），而非逐帧视觉标注；模型输入是每例 6–12 张 1920×1080 关键帧、且 prompt 明确禁止使用病史/病理/参考报告。痔（hemorrhoid 60/91 阳性）在静态白光抽帧上常不可见或不可判定；“内镜下息肉切除”等治疗记录、部位描述也无法从抽帧得出。这解释了 hemorrhoid/diverticulum/erosion 召回为 0 以及 3 例全漏检中参考含“息肉切除”的现象，属于**信息不可观测**而非单纯模型能力问题。
2. **评估口径**：主指标只统计 `lesions[].certainty == "definite"` 且类型映射到 5 个主类的病灶；`probable/possible/uncertain` 仅在 any-mention 次要分析中计入。模型在不确定时较为保守（输出空 lesions 或中文“未见明显异常”），使 precision 高而 recall 低（E1 polyp P=0.857、R=0.500；E2/E3 类似）。ROUGE-L 为字符级、与参考 findings/impression 字段比对；参考文本长度与模板差异、模型偏好概括性表述会进一步压低分值。
3. **模型间差异**：
   - Qwen3.8-27B（E1）文字最完整、合法率 100%，主类检出最好（polyp F1 0.632；micro-F1 0.324），但存在少量溃疡/炎症假阳性；其 findings/impression 全部非空中文字段。
   - Lingshu-32B（E3）合法率 100%、中文完整、ROUGE-L 最高（findings 0.176 / impression 0.264），但病灶检出更保守（polyp F1 0.375），存在 multi-lesion 计数偏多与少数非标准 type（如“粪便嵌顿”）导致映射丢失。
   - Lingshu-7B（E2）速度最快且 JSON 合法率 95.65%，但输出显著稀疏：test 22 份有效报告中 `endoscopic_findings` 仅 1/22 非空、`visual_impression` 13/22 非空（非空均为中文），且出现 `size_mm` 类型错误；主指标最低。Non-empty 中文字段无英文输出。
4. **输入预处理影响**：统一 `max_pixels=802816` 下，Qwen 输入约 7.1–7.3k prompt tokens，Lingshu 约 8.9–9.2k（image processor 差异）；单例 6–12 帧、每帧 1920×1080 会被下采样，微小结肠息肉与黏膜细节可能丢失。
5. **样本量与置信区间**：test 仅 23 例（support：polyp 12、hemorrhoid 15、diverticulum 2、erosion 1、scar 0），bootstrap 95% CI 很宽（如 E1 macro-F1 [0.088, 0.305]）；class-level CI 对稀少类多为 [0, 0]，不宜据此做单一显著排序。

## 4. 与模型官方报告结果的差异

- 官方发布（Lingshu-Med 系列、Qwen 系列）通常在其自建/公开多模态医学基准（医学 VQA、临床报告生成、通用视觉问答等，英文或特定中文评测集）上给出准确率/ROUGE/BLEU 等指标，往往是**给定更多上下文、多轮或不同评测协议**，且分割/报告任务与本研究不完全对应。
- 本研究是**严格零样本、纯图像、中文结构化 JSON 报告 + 7 类病例级标签 F1**，数据为私有 91 例中国结肠镜导出数据（train/val/test 冻结划分），且要求 schema 合法、禁止使用临床病史和参考报告。评测目标（结构化病灶检出 + 文本相似度）与官方榜单差异很大，数值不可直接对比；官方高分不意味着在本院私有数据、纯视觉抽帧、严格 JSON schema 条件下能达到同等水平。
- 本次未在服务器本地核实官方 README 的具体榜单数值（模型 README 读取被中断，且 huggingface 不可达），因此本报告不引用未经验证的官方数字；如需逐项对比，建议后续先核对本地 `/root/workspace/models/*/README.md` 的官方评测表并明确其任务/指标定义。

## 5. 与息肉分割领域其他工作的差异

- **任务与监督不同**：息肉分割（Kvasir-SEG、CVC-ClinicDB、ETIS 等）是像素级二分类，使用逐帧 mask 监督训练，报告 Dice / IoU（典型有监督 SOTA 在公共数据集上 Dice 约 0.85–0.94 量级，如 U-Net 约 0.8、PraNet/Polyp-PVT/SSFormer 等约 0.9 左右；具体数值随数据集与训练设置变化）。本研究是**零样本视觉语言报告生成 + 病灶类型病例级多标签识别**，没有像素级标注，指标是 case-level P/R/F1 与字符 ROUGE-L，二者不可直接横比。
- **输入信息不同**：分割模型通常使用完整视频帧或逐帧图像并可在所有帧上推理；本研究每例仅 6–12 张关键帧，且 754 帧均为 1920×1080 下采样输入，微小息肉召回天然受限。本研究报告的 polyp 病例级 recall 0.18–0.50，远低于监督分割的 Dice，但反映的是不同任务/监督/数据条件下的能力，不应解读为“分割性能差”。
- **标签差异**：分割的 ground truth 是像素 mask（可见病灶）；本研究的 polyp 标签来自临床诊断文本，包含操作记录或非抽帧可见病灶，病例级标签与视觉可见性不一致会额外拉低召回。

## 6. 下一阶段（P5：LoRA / QLoRA 微调）汇总与准备

1. **数据构造**：使用 `code/build_sft_data.py` 从 train/val（禁止 test）生成 LLaMA-Factory ShareGPT 与 ms-swift 多模态 SFT 数据，并进行零 test 泄漏校验；建议针对 P4 发现的问题在训练目标中强化：完整 `endoscopic_findings` / `visual_impression` 中文字段、`size_mm` 仅 number/null、明确 lesion type 映射与 certainty 规范，必要时对稀疏的 hemorrhoid/diverticulum/erosion 做提示/采样均衡。
2. **P5a Pilot（Lingshu-7B LoRA）**：`CUDA_VISIBLE_DEVICES=4 MODEL=lingshu-7b QUANT=none bash scripts/train_lora.sh`（v2.2 已切换 ms-swift 4.6.2）；仅在 val 上选择最佳 checkpoint，用 `LORA_PATH=... bash scripts/serve_vllm.sh` 或 `swift export --merge_lora true` 合并后本地 vLLM 服务；在 val 上验证后仅对 test 评估一次（E4），写 `handoff/05a_pilot.md`。
3. **P5b 主对比（4-bit QLoRA，GPU 4）**：`MODEL=qwen3.8-27b QUANT=bnb4 bash scripts/train_lora.sh`（E5）与 `MODEL=lingshu-32b QUANT=bnb4 bash scripts/train_lora.sh`（E6）；同样严格在 val 上选 checkpoint，再 test 单向评估一次，写 `handoff/05b_lora.md`。
4. **风险与注意事项**：
   - GPU 4 仍有其他租户 ~18–22 GiB 占用，训练/服务需保持 `MEM_UTIL` 与 60 GB 上限；P4 经验显示 vLLM 0.35 的旧版 `guided_json` 不可靠，如微调后仍需强制结构化输出，建议 Local Agent 评估 `structured_outputs`/`response_format` 或加强 SFT 目标约束。
   - E2 暴露的格式错误（`size_mm` 字符串）应在 SFT 数据中显式纠偏；评估时继续保持主指标 certainty=definite 与 any-mention 次要分析的分离口径。
   - 冻结划分 `splits/split_v1.csv` 不得改动；所有 handoff 提交前必须运行 `python3 scripts/check_public_repo_safety.py`，只提交聚合 `handoff/*.md`。
