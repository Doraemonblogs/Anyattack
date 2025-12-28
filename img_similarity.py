#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
from pathlib import Path
from typing import List, Dict
import math

import numpy as np

try:
    import torch
except ImportError as e:
    raise SystemExit("需要安装 torch：pip install torch") from e

try:
    import open_clip
except ImportError as e:
    raise SystemExit("需要安装 open_clip_torch：pip install open_clip_torch") from e

try:
    from PIL import Image
except ImportError as e:
    raise SystemExit("需要安装 pillow：pip install pillow") from e


def summarize(values: List[float]) -> Dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return {"count": 0, "mean": float("nan"), "std": float("nan"),
                "min": float("nan"), "max": float("nan")}
    return {
        "count": int(arr.size),
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=0)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def list_ids(orig_dir: Path, adv_dir: Path) -> List[int]:
    """
    扫描 orig_dir 中 *.jpg 和 adv_dir 中 *.png，取 stem 为数字的并集 id。
    """
    orig_ids = {int(p.stem) for p in orig_dir.glob("*.jpg") if p.stem.isdigit()}
    adv_ids = {int(p.stem) for p in adv_dir.glob("*.png") if p.stem.isdigit()}
    return sorted(orig_ids.union(adv_ids))


@torch.no_grad()
def encode_image(model, preprocess, image_path: Path, device: torch.device) -> torch.Tensor:
    """
    返回 L2-normalized 的图像特征向量 shape=(D,)
    """
    img = Image.open(image_path).convert("RGB")
    x = preprocess(img).unsqueeze(0).to(device)  # (1,3,H,W)
    feat = model.encode_image(x)                 # (1,D)
    feat = feat / feat.norm(dim=-1, keepdim=True)
    return feat.squeeze(0).float().cpu()


def cosine_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    # a,b 均为 L2-normalized
    return float(torch.sum(a * b).item())


def main():
    parser = argparse.ArgumentParser(
        description="用 CLIPScore(基于CLIP图像特征余弦相似度)评估 i.jpg vs i.png，并输出txt统计"
    )
    parser.add_argument("--orig_dir", required=True, help="原始图像文件夹（包含 i.jpg）")
    parser.add_argument("--adv_dir", required=True, help="对抗图像文件夹（包含 i.png）")
    parser.add_argument("--out_txt", required=True, help="输出txt文件路径")
    parser.add_argument("--model", default="ViT-B-32", help="open_clip 模型名，默认 ViT-B-32")
    parser.add_argument("--pretrained", default="openai", help="预训练权重名，默认 openai")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"], help="运行设备")
    parser.add_argument("--batch_cache", action="store_true",
                        help="启用特征缓存（同一图像只算一次）。默认每对都算一次，缓存对大数据集更快。")
    args = parser.parse_args()

    orig_dir = Path(args.orig_dir)
    adv_dir = Path(args.adv_dir)
    out_txt = Path(args.out_txt)

    if not orig_dir.exists() or not orig_dir.is_dir():
        raise SystemExit(f"orig_dir 不存在或不是文件夹：{orig_dir}")
    if not adv_dir.exists() or not adv_dir.is_dir():
        raise SystemExit(f"adv_dir 不存在或不是文件夹：{adv_dir}")

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    # 加载 CLIP
    model, _, preprocess = open_clip.create_model_and_transforms(
        args.model, pretrained=args.pretrained
    )
    model.eval().to(device)

    ids = list_ids(orig_dir, adv_dir)
    if not ids:
        raise SystemExit("没有找到符合命名规则的图片（i.jpg / i.png）。")

    # 可选缓存
    feat_cache = {}  # path -> torch.Tensor

    def get_feat(p: Path) -> torch.Tensor:
        if args.batch_cache and str(p) in feat_cache:
            return feat_cache[str(p)]
        f = encode_image(model, preprocess, p, device)
        if args.batch_cache:
            feat_cache[str(p)] = f
        return f

    scores: List[float] = []
    missing_orig = 0
    missing_adv = 0
    processed = 0

    lines: List[str] = []
    lines.append("CLIPScore 评估报告（图像-图像：CLIP image embedding cosine similarity）")
    lines.append(f"orig_dir: {orig_dir}")
    lines.append(f"adv_dir : {adv_dir}")
    lines.append(f"model   : {args.model}")
    lines.append(f"pretrained: {args.pretrained}")
    lines.append(f"device  : {device}")
    lines.append(f"cache   : {bool(args.batch_cache)}")
    lines.append("-" * 80)
    lines.append("逐样本结果：")
    lines.append("id\tCLIPScore(cosine)")

    for i in ids:
        orig_path = orig_dir / f"{i}.jpg"
        adv_path = adv_dir / f"{i}.png"

        if not orig_path.exists():
            missing_orig += 1
            lines.append(f"{i}\tNA\t# 缺少原始图像: {orig_path.name}")
            continue
        if not adv_path.exists():
            missing_adv += 1
            lines.append(f"{i}\tNA\t# 缺少对抗图像: {adv_path.name}")
            continue

        f1 = get_feat(orig_path)
        f2 = get_feat(adv_path)
        score = cosine_sim(f1, f2)  # [-1,1]，一般图像相似度会落在较高正值区间

        scores.append(score)
        processed += 1
        lines.append(f"{i}\t{score:.6f}")

    lines.append("-" * 80)
    lines.append("总体统计：")
    lines.append(f"总索引数(并集): {len(ids)}")
    lines.append(f"成功处理对数 : {processed}")
    lines.append(f"缺少原始图像 : {missing_orig}")
    lines.append(f"缺少对抗图像 : {missing_adv}")
    lines.append("")

    s = summarize(scores)
    lines.append(
        f"CLIPScore 统计: count={s['count']}, mean={s['mean']:.6f}, std={s['std']:.6f}, "
        f"min={s['min']:.6f}, max={s['max']:.6f}"
    )
    lines.append("")
    lines.append("注：此处 CLIPScore 定义为 CLIP 图像特征的余弦相似度（已做L2归一化）。")

    out_txt.parent.mkdir(parents=True, exist_ok=True)
    out_txt.write_text("\n".join(lines), encoding="utf-8")
    print(f"完成：报告已写入 {out_txt}")


if __name__ == "__main__":
    main()
