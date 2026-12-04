# -*- coding: utf-8 -*-
"""
ACOS 四元组抽取 —— 通用评测脚本(精确率 / 召回率 / F1)
======================================================

评测口径(与官方排名一致):
  1. 相同 ID 内逐一匹配各四元组; 仅当 AspectTerms / OpinionTerms /
     Categories / Polarities 四个字段全部相等时, 该四元组才算正确;
  2. 记: P = 预测四元组总个数, G = 真实标注四元组总个数,
         S = 正确的四元组个数(同一 ID 内逐条匹配, 每条金标最多被匹配一次);
     (1) Precision = S / P
     (2) Recall    = S / G
     (3) F1        = 2 * Precision * Recall / (Precision + Recall)
  3. 以 F1-score 作为最终评测指标进行排名。

用法:
  # 对任意模型的 Result.csv(无表头) 判分, 金标默认用训练集 Train_labels.csv
  python src/evaluate.py --pred data/llm/Result.csv

  # 指定金标文件 / 仅评估部分 id / 写出报告
  python src/evaluate.py --pred xxx.csv --gold yyy.csv --ids 1,2,3 --out rpt.txt

  # 用与 model_baseline 一致的 dev 切分(seed=42, 15%)评估, 便于跨模型对比
  python src/evaluate.py --pred dev_pred.csv --dev --seed 42 --dev-ratio 0.15

输入格式:
  pred: 官方提交格式, 无表头, 列序 id,AspectTerms,OpinionTerms,Categories,Polarities
        (隐式方面词/观点词用 '_', 与金标一致; 脚本会统一归一)
  gold: Train_labels.csv(含表头与偏移列, 脚本只取 id 与四个字段)
        或任意同构四列 CSV(含表头 id,AspectTerms,OpinionTerms,Categories,Polarities)
"""

import argparse
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

# 把 src/ 加入 sys.path, 复用 config 里的路径
_HERE = Path(__file__).resolve().parent
_SRC_DIR = _HERE
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from config import (  # noqa: E402
    TRAIN_LABELS_PATH, TRAIN_REVIEWS_PATH, LOG_DIR,
)

# 四元组字段固定顺序
QUAD_KEYS = ("AspectTerms", "OpinionTerms", "Categories", "Polarities")


# ======================================================================
# 字段归一: 空白 / '_' / 'nan' 等统一为空串, 保证金标与预测可比
# ======================================================================
def _norm(v) -> str:
    if v is None:
        return ""
    s = str(v).strip()
    if s in ("_", "", "nan", "NaN", "None", "null", "NULL"):
        return ""
    return s


def _to_quad(row) -> tuple:
    """从一行(pandas Series 或 4 元可迭代)取四元组并归一, 返回 tuple。"""
    if isinstance(row, (tuple, list)) and len(row) >= 4:
        a, o, c, p = row[0], row[1], row[2], row[3]
    else:
        a = row.get("AspectTerms")
        o = row.get("OpinionTerms")
        c = row.get("Categories")
        p = row.get("Polarities")
    return (_norm(a), _norm(o), _norm(c), _norm(p))


# ======================================================================
# 加载: 金标 / 预测 -> dict[id] -> list[quad_tuple]
# ======================================================================
def load_gold(gold_path: Path) -> dict:
    """加载真实标注, 按 id 聚合为四元组列表(保持原顺序, 不去重)。"""
    df = pd.read_csv(gold_path, encoding="utf-8-sig", dtype=str)
    df.columns = [c.strip() for c in df.columns]
    # 兼容两种表头: 完整 Train_labels(含偏移) / 精简四列
    for col in ("id",) + QUAD_KEYS:
        if col not in df.columns:
            raise ValueError("金标文件缺少列: %s (实际列: %s)" % (col, list(df.columns)))
    df["id"] = df["id"].astype(int)
    gold = defaultdict(list)
    for _, r in df.iterrows():
        gold[int(r["id"])].append(_to_quad(r))
    return dict(gold)


def load_pred(pred_path: Path) -> dict:
    """加载预测结果(官方无表头格式), 按 id 聚合为四元组列表。"""
    df = pd.read_csv(pred_path, encoding="utf-8-sig", dtype=str, header=None)
    # 若首行是表头(id,...) 则剔除
    if df.shape[1] >= 1 and str(df.iloc[0, 0]).strip().lower() == "id":
        df = df.iloc[1:].reset_index(drop=True)
    if df.shape[1] < 5:
        raise ValueError("预测文件列数不足 5 (id + 4 字段), 实际: %d" % df.shape[1])
    df = df.iloc[:, :5]
    df.columns = ["id"] + list(QUAD_KEYS)
    df = df[df["id"].astype(str).str.strip() != ""]  # 去掉空行
    df["id"] = df["id"].astype(int)
    pred = defaultdict(list)
    for _, r in df.iterrows():
        pred[int(r["id"])].append(_to_quad(r))
    return dict(pred)


# ======================================================================
# 核心判分: 同 ID 内逐一匹配
# ======================================================================
def score(gold: dict, pred: dict, ids=None) -> dict:
    """计算 P/R/F1。

    匹配规则: 同一 ID 内, 金标与预测均视为多重集合; 对每个不重复四元组,
    命中数 = min(金标出现次数, 预测出现次数), 逐条匹配避免重复计数。
    S / P / G 为全语料聚合。
    """
    if ids is None:
        ids = sorted(set(gold) | set(pred))
    S = P = G = 0
    per_id = []
    for rid in ids:
        g = gold.get(rid, [])
        p = pred.get(rid, [])
        cg, cp = Counter(g), Counter(p)
        s_id = sum((cg & cp).values())   # 多重集合交集大小 = 该 id 正确数
        S += s_id
        P += len(p)
        G += len(g)
        per_id.append((rid, s_id, len(p), len(g)))

    precision = S / P if P else 0.0
    recall = S / G if G else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    return {
        "S": S, "P": P, "G": G,
        "precision": precision, "recall": recall, "f1": f1,
        "n_ids": len(ids),
        "ids_with_gold": sum(1 for rid in ids if gold.get(rid)),
        "ids_with_pred": sum(1 for rid in ids if pred.get(rid)),
        "per_id": per_id,
    }


# ======================================================================
# dev 切分: 与 model_baseline 完全一致(seed=42, 打乱训练评论 id, 取前 15%)
# ======================================================================
def dev_split(seed: int = 42, dev_ratio: float = 0.15,
              reviews_path: Path = TRAIN_REVIEWS_PATH) -> list:
    import numpy as np
    tr = pd.read_csv(reviews_path, encoding="utf-8-sig")
    all_ids = np.array(sorted(tr["id"].astype(int).tolist()))
    rng = np.random.default_rng(seed)
    rng.shuffle(all_ids)
    n_dev = max(1, int(round(len(all_ids) * dev_ratio)))
    return sorted(all_ids[:n_dev].tolist())


# ======================================================================
# 报告输出
# ======================================================================
def format_report(m: dict, pred_path: Path, gold_path: Path, ids_note: str = "") -> str:
    lines = []
    lines.append("=" * 70)
    lines.append("ACOS 四元组评测报告")
    lines.append("=" * 70)
    lines.append("预测文件: %s" % pred_path)
    lines.append("金标文件: %s" % gold_path)
    if ids_note:
        lines.append("评估范围: %s" % ids_note)
    lines.append("-" * 70)
    lines.append("评估 id 数      : %d" % m["n_ids"])
    lines.append("  其中有金标 id : %d" % m["ids_with_gold"])
    lines.append("  其中有预测 id : %d" % m["ids_with_pred"])
    lines.append("-" * 70)
    lines.append("预测四元组总数 P = %d" % m["P"])
    lines.append("真实四元组总数 G = %d" % m["G"])
    lines.append("正确四元组数   S = %d" % m["S"])
    lines.append("-" * 70)
    lines.append("Precision = S/P = %.6f" % m["precision"])
    lines.append("Recall    = S/G = %.6f" % m["recall"])
    lines.append("F1-score  = 2PR/(P+R) = %.6f   <-- 排名指标" % m["f1"])
    lines.append("=" * 70)
    if m["G"] == 0:
        lines.append("[警告] 真实标注总数 G=0, Recall/F1 无意义; 请确认金标文件与评估 id 匹配。")
    if m["ids_with_gold"] == 0 and m["P"] > 0:
        lines.append("[警告] 预测覆盖的 id 在金标中均无标注, 无法判分。")
    return "\n".join(lines)


# ======================================================================
# 主入口
# ======================================================================
def parse_args():
    p = argparse.ArgumentParser(description="ACOS 四元组抽取 P/R/F1 评测")
    p.add_argument("--pred", required=True, help="预测 Result.csv 路径(无表头)")
    p.add_argument("--gold", default=str(TRAIN_LABELS_PATH),
                   help="真实标注文件路径(默认 Train_labels.csv)")
    p.add_argument("--ids", default=None,
                   help="只评估指定 id, 逗号分隔, 如 1,2,3; 不填则取金标与预测的 id 并集")
    p.add_argument("--dev", action="store_true",
                   help="用固定 dev 切分评估(seed=42, 15%), 与 model_baseline 可比")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--dev-ratio", type=float, default=0.15)
    p.add_argument("--out", default=None, help="报告另存为文本文件")
    return p.parse_args()


def main():
    args = parse_args()
    pred_path = Path(args.pred)
    gold_path = Path(args.gold)

    gold = load_gold(gold_path)
    pred = load_pred(pred_path)

    if args.dev:
        ids = dev_split(args.seed, args.dev_ratio)
        note = "dev 切分(seed=%d, ratio=%.2f), 共 %d 个 id" % (args.seed, args.dev_ratio, len(ids))
        # dev 切分下, 只评估既有金标又有预测的 id, 并提示缺失
        scorable = [i for i in ids if i in gold]
        missing_pred = [i for i in ids if i not in pred]
        if missing_pred:
            print("[提示] dev 中有 %d 个 id 无预测, 将按 0 预测处理(拉低 Precision/Recall)"
                  % len(missing_pred))
        ids = scorable
    elif args.ids:
        ids = sorted(int(x) for x in args.ids.split(",") if x.strip())
        note = "指定 id, 共 %d 个" % len(ids)
    else:
        ids = sorted(set(gold) | set(pred))
        note = "金标与预测 id 并集, 共 %d 个" % len(ids)

    m = score(gold, pred, ids)
    report = format_report(m, pred_path, gold_path, note)
    print(report)

    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(report + "\n", encoding="utf-8")
        print("[报告] 已写入 %s" % out)


if __name__ == "__main__":
    main()
