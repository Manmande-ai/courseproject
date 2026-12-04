# -*- coding: utf-8 -*-
"""
LLM SFT 数据构造脚本
====================

职责:
  将 Train_reviews.csv 与 Train_labels.csv 聚合成 LLaMA-Factory 可直接读取的
  alpaca 格式 JSON(sft_train.json), 并生成对应的 dataset_info.json。

聚合规则:
  1. 按 id 对 Train_labels.csv 做 groupby, 同一评论的多个四元组合并为一个 list;
  2. AspectTerms 中的占位符 "_" 统一转为空字符串 ""(与 Prompt 示例一致);
  3. 丢弃偏移列(A_start/A_end/O_start/O_end), 生成式抽取不需要位置信息;
  4. 输出字段顺序固定: AspectTerms, OpinionTerms, Categories, Polarities;
  5. 用 str(list[dict]) 输出单引号风格字符串, 推理时用 ast.literal_eval 解析。

运行:
  python -m src.llm.build_sft_dataset
  或在 src 目录下: python llm/build_sft_dataset.py
"""

import json
import sys
from pathlib import Path

import pandas as pd

# 兼容两种运行方式: 作为模块运行 / 直接运行脚本
_SRC_DIR = Path(__file__).resolve().parents[1]
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from config import (  # noqa: E402
    LLM_DIR,
    LLM_SFT_TRAIN_PATH,
    LLM_DATASET_INFO_PATH,
    TRAIN_REVIEWS_PATH,
    TRAIN_LABELS_PATH,
)

# ----------------------------------------------------------------------
# Prompt 模板(固定写入 instruction 字段)
#
# 设计依据(全部来自 Train_labels.csv 的 6633 条 gold 统计):
#   - 71.39% 的四元组无方面词(4735/6633), 故必须显式说明"无属性词就写 ''";
#   - AspectTerms / OpinionTerms 100% 是评论原文的连续子串(0 例外), 故要求逐字截取;
#   - 无方面词时类别不一定是"整体": 整体 2810、使用体验 948、价格 345、功效 318、真伪 161;
#   - "一般" 26/28 判中性、"还行" 51/54 判正面; "不"开头观点词 761/938 是正面;
#   - 单条评论均值 2.05 个四元组, 1~4 个占 96.8%, 最多 7 个, 最少 1 个。
#
# 长度约束: 正文 719 字(约 576 token)。最长答案(363 token) + 聊天模板后,
#   最长样本约 1004 token, 因此 config/llm_*.yaml 的 cutoff_len 需从 1024 提到 1280,
#   否则该样本会被尾部截断, 训练时学到不完整的四元组列表。
# ----------------------------------------------------------------------
INSTRUCTION = """抽取化妆品评论的 ACOS 四元组，按原文顺序只输出列表。

输出（单引号，键序固定）：
[{'AspectTerms': '', 'OpinionTerms': '很好', 'Categories': '整体', 'Polarities': '正面'}]
Categories 取：整体、使用体验、功效、价格、物流、气味、包装、真伪、服务、其他、成分、尺寸、新鲜度
Polarities 取：正面、负面、中性

规则：
1.AspectTerms、OpinionTerms 必须是原文里的连续片段，不许改写或造词。
2.71% 的四元组无方面词：原文没出现具体属性词就写 ''，不要编造。
3.无方面词不等于"整体"：划算→价格，是正品→真伪，不油腻→使用体验，好用→整体。
4.真伪/整体/使用体验多无方面词；成分/服务/物流/包装/气味多有方面词。
5.观点词连带否定词、程度词（不好、很划算）；客观叙述（收到、用三天）不取。
6.极性：一般、一般般→中性；还行、还好、还可以、不错→正面；"不"开头多为正面（不油腻、不贵）。
7.有几个评价就输出几个，不合并、不重复；一般 1~4 个，最多 7 个，每条至少 1 个。

示例：
评论：包装太随便了，连个包装盒都没有
输出：[{'AspectTerms': '包装', 'OpinionTerms': '太随便了', 'Categories': '包装', 'Polarities': '负面'}, {'AspectTerms': '包装盒', 'OpinionTerms': '没有', 'Categories': '包装', 'Polarities': '负面'}]

评论："""

# 四元组字段固定顺序
QUAD_KEYS = ("AspectTerms", "OpinionTerms", "Categories", "Polarities")


def build_quad(row: pd.Series) -> dict:
    """将一行标签转为四元组 dict, AspectTerms 的 "_" 转为空字符串。"""
    aspect = row["AspectTerms"]
    aspect = "" if (pd.isna(aspect) or str(aspect).strip() == "_") else str(aspect).strip()
    return {
        "AspectTerms": aspect,
        "OpinionTerms": str(row["OpinionTerms"]).strip(),
        "Categories": str(row["Categories"]).strip(),
        "Polarities": str(row["Polarities"]).strip(),
    }


def main() -> None:
    # 1. 读取原始数据
    reviews = pd.read_csv(TRAIN_REVIEWS_PATH, encoding="utf-8-sig")
    labels = pd.read_csv(TRAIN_LABELS_PATH, encoding="utf-8-sig")

    # 2. 按 id 聚合四元组, 保持原始顺序
    labels["quad"] = labels.apply(build_quad, axis=1)
    quads_by_id = (
        labels.groupby("id", sort=True)["quad"]
        .apply(list)
        .to_dict()
    )

    # 3. 构造 alpaca 格式样本
    samples = []
    for _, row in reviews.iterrows():
        rid = row["id"]
        review = str(row["Reviews"]).strip()
        quads = quads_by_id.get(rid, [])
        # 用 str() 输出单引号风格, 与 Prompt 示例一致; 推理侧用 ast.literal_eval 解析
        output = str(quads)
        samples.append({
            "instruction": INSTRUCTION,
            "input": review,
            "output": output,
        })

    # 4. 写出 sft_train.json
    LLM_DIR.mkdir(parents=True, exist_ok=True)
    with open(LLM_SFT_TRAIN_PATH, "w", encoding="utf-8") as f:
        json.dump(samples, f, ensure_ascii=False, indent=2)

    # 5. 写出 dataset_info.json(LLaMA-Factory 数据集注册)
    dataset_info = {
        "sft_train": {
            "file_name": LLM_SFT_TRAIN_PATH.name,
            "formatting": "alpaca",
            "columns": {
                "prompt": "instruction",
                "query": "input",
                "response": "output",
            },
        }
    }
    with open(LLM_DATASET_INFO_PATH, "w", encoding="utf-8") as f:
        json.dump(dataset_info, f, ensure_ascii=False, indent=2)

    # 6. 统计输出
    n_reviews = len(reviews)
    n_quads = sum(len(v) for v in quads_by_id.values())
    n_empty_aspect = sum(
        1 for quads in quads_by_id.values() for q in quads if not q["AspectTerms"]
    )
    print(f"[OK] 训练样本数: {len(samples)}")
    print(f"[OK] 评论数: {n_reviews}, 四元组总数: {n_quads}")
    print(f"[OK] 空属性词(整体)四元组数: {n_empty_aspect} ({n_empty_aspect / max(n_quads, 1):.1%})")
    print(f"[OK] 数据文件: {LLM_SFT_TRAIN_PATH}")
    print(f"[OK] 注册文件: {LLM_DATASET_INFO_PATH}")
    print(f"[OK] prompt 长度: {len(INSTRUCTION)} 字, 结尾: {INSTRUCTION[-6:]!r}")


if __name__ == "__main__":
    main()
