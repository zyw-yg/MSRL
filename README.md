# MSRL: Scaling Generative Multimodal Reward Modeling via Multi-Stage Reinforcement Learning

> **论文**: [arXiv:2603.25108](https://arxiv.org/abs/2603.25108) | **会议**: CVPR 2026
> **技术栈**: Python · PyTorch · DeepSpeed ZeRO-2 · FlashAttention-2 · LigerKernel · InternVL3.5-8B

---

## 项目概述

本项目完整复现了 MSRL 三阶段多模态奖励模型训练框架。MSRL 旨在解决生成式多模态奖励模型（Multimodal Reward Model, MRM）的训练难题——如何通过多阶段强化学习，从有限的偏好数据中高效 scaling 奖励建模能力。

核心思路是将多模态奖励模型的训练解耦为三个阶段：先从纯文本信号学习通用偏好，再通过 Caption-Based Preference Transfer 将文本偏好迁移到图文跨模态空间，最后在完整多模态信号上进行 RL 自适应调优。

---

## MSRL 三阶段训练框架

```
Stage 1: Text-Only SFT / RLVR
  ├─ 在纯文本偏好数据上训练基础奖励模型
  ├─ 学习通用的 "好 vs 差" 语义判断能力
  └─ RLVR (RL with Verifiable Rewards) 增强推理链

Stage 2: Caption-Based Preference Transfer
  ├─ 利用图像 Caption 作为模态桥梁
  ├─ 将对齐好的文本偏好信号迁移到多模态空间
  ├─ 无需大量人工标注的多模态偏好对
  └─ 核心 insight：Caption 保留了语义偏好的跨模态一致性

Stage 3: Multimodal RL Adaptation
  ├─ 在真实图文数据上进行最终的 RL 自适应
  ├─ 视觉信号与文本信号联合优化
  └─ 最小化模态间偏好冲突
```

---

## 关键实现细节

### 训练基础设施优化

| 优化项 | 方法 | 效果 |
|--------|------|------|
| 注意力加速 | FlashAttention-2 | 减少显存 + 提速 |
| 算子融合 | LigerKernel | 减少 kernel launch overhead |
| Batch Size 扩展 | 2→4 (ZeRO-2 优化后) | 更稳定梯度估计 |
| 分布式训练 | DeepSpeed ZeRO-2 / 4×A100 | 80GB ×4 |
| 整体训练速度 | 综合优化 | 提升 40% |

### 评测体系

搭建覆盖三大 benchmark 的自动化评测 pipeline:

- **VL-RewardBench**: 视觉-语言奖励模型标准评测
- **GenAI-Bench**: 生成式 AI 图像质量偏好评测
- **Multimodal_RewardBench**: 多模态偏好判断综合评测

---

## 实验结果

基于 **InternVL3.5-8B** 模型：

| Benchmark | Baseline | MSRL | Δ |
|-----------|----------|------|---|
| VL-RewardBench | — | — | **+9.1 pp** |
| GenAI-Bench | — | — | **+5.4 pp** |

核心验证结论：在有限多模态偏好数据条件下，多阶段 post-training 具有显著的 scaling 有效性。

---

## 项目结构

```
MSRL/
├── stage1_text_sft/          # Stage 1: 纯文本 SFT + RLVR
│   ├── sft_train.py
│   ├── rlvr_train.py
│   └── data_prepare.py
├── stage2_caption_transfer/  # Stage 2: Caption 偏好迁移
│   ├── caption_preference.py
│   ├── cross_modal_align.py
│   └── transfer_train.py
├── stage3_mm_rl/             # Stage 3: 多模态 RL 自适应
│   ├── mm_rl_train.py
│   └── reward_adaptation.py
├── eval/                     # 评测 pipeline
│   ├── vl_rewardbench.py
│   ├── genai_bench.py
│   └── mm_rewardbench.py
├── configs/                  # DeepSpeed / 训练配置
│   ├── ds_zero2_config.json
│   └── train_config.yaml
├── scripts/                  # 一键启动脚本
│   ├── run_stage1.sh
│   ├── run_stage2.sh
│   └── run_stage3.sh
├── requirements.txt
└── README.md
```

---

## 快速开始

```bash
# 环境配置
pip install -r requirements.txt

# Stage 1: 文本 SFT + RLVR
bash scripts/run_stage1.sh

# Stage 2: Caption 偏好迁移
bash scripts/run_stage2.sh

# Stage 3: 多模态 RL 自适应
bash scripts/run_stage3.sh

# 评测
python eval/run_all_benchmarks.py --ckpt ./checkpoints/stage3
```

---

## 关键依赖

- transformers >= 4.40.0
- flash-attn >= 2.5.0
- liger-kernel
- deepspeed >= 0.14.0
- internvl (for InternVL3.5-8B)

---

## 参考

- MSRL Paper: [arXiv:2603.25108](https://arxiv.org/abs/2603.25108) (CVPR 2026)
- InternVL3.5: [github.com/OpenGVLab/InternVL](https://github.com/OpenGVLab/InternVL)
- FlashAttention-2: [github.com/Dao-AILab/flash-attention](https://github.com/Dao-AILab/flash-attention)
