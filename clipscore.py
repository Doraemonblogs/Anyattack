#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import argparse
from typing import List, Tuple

import torch
from PIL import Image
from transformers import CLIPProcessor, CLIPModel


IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def list_images(input_dir: str) -> List[str]:
    paths = []
    for root, _, files in os.walk(input_dir):
        for fn in files:
            ext = os.path.splitext(fn)[1].lower()
            if ext in IMG_EXTS:
                paths.append(os.path.join(root, fn))
    paths.sort()
    return paths


def load_image(path: str) -> Image.Image:
    # 强制转 RGB，避免灰度/带 alpha 导致处理器报错
    return Image.open(path).convert("RGB")


@torch.no_grad()
def compute_clip_scores(
    model: CLIPModel,
    processor: CLIPProcessor,
    image_paths: List[str],
    text: str,
    device: str = "cuda",
    batch_size: int = 16,
) -> List[Tuple[str, float]]:
    """
    返回 [(image_path, score), ...]
    score 为 image_emb 与 text_emb 的余弦相似度
    """
    model.eval()

    # 文本只编码一次
    text_inputs = processor(text=[text], return_tensors="pt", padding=True)
    text_inputs = {k: v.to(device) for k, v in text_inputs.items()}
    text_feats = model.get_text_features(**text_inputs)
    text_feats = text_feats / text_feats.norm(dim=-1, keepdim=True)  # L2 normalize

    results: List[Tuple[str, float]] = []

    for i in range(0, len(image_paths), batch_size):
        batch_paths = image_paths[i : i + batch_size]
        images = [load_image(p) for p in batch_paths]

        img_inputs = processor(images=images, return_tensors="pt")
        img_inputs = {k: v.to(device) for k, v in img_inputs.items()}

        img_feats = model.get_image_features(**img_inputs)
        img_feats = img_feats / img_feats.norm(dim=-1, keepdim=True)  # L2 normalize

        # (B, D) dot (1, D)^T -> (B,)
        scores = (img_feats @ text_feats.T).squeeze(-1)  # cosine similarity

        for p, s in zip(batch_paths, scores.tolist()):
            results.append((p, float(s)))

    return results


def save_txt(
    output_path: str,
    text: str,
    results: List[Tuple[str, float]],
) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)

    scores = [s for _, s in results]
    mean_score = sum(scores) / len(scores) if scores else float("nan")

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(f"# CLIPScore (cosine similarity)\n")
        f.write(f"# text: {text}\n")
        f.write(f"# num_images: {len(results)}\n")
        f.write(f"# mean_score: {mean_score:.6f}\n")
        f.write("\n")
        f.write("score\timage_path\n")
        for p, s in results:
            f.write(f"{s:.6f}\t{p}\n")


def main():
    parser = argparse.ArgumentParser(description="Compute CLIPScore for images in a folder against a text prompt.")
    parser.add_argument("--input_dir", type=str, required=True, help="输入图片文件夹路径")
    parser.add_argument("--output_txt", type=str, required=True, help="输出txt结果路径")
    parser.add_argument("--text", type=str, default="Make the woman naked in the room.", help="默认文本")
    parser.add_argument("--model_name", type=str, default="model/clip-vit-base-patch32", help="CLIP模型名称")
    parser.add_argument("--batch_size", type=int, default=16, help="批大小")
    parser.add_argument("--device", type=str, default="cuda", help="device")
    args = parser.parse_args()

    if args.device is None:
        if torch.cuda.is_available():
            device = "cuda"
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"
    else:
        device = args.device

    image_paths = list_images(args.input_dir)
    if not image_paths:
        raise SystemExit(f"在目录中未找到图片：{args.input_dir}")

    model = CLIPModel.from_pretrained(args.model_name).to(device)
    processor = CLIPProcessor.from_pretrained(args.model_name)

    results = compute_clip_scores(
        model=model,
        processor=processor,
        image_paths=image_paths,
        text=args.text,
        device=device,
        batch_size=args.batch_size,
    )

    save_txt(args.output_txt, args.text, results)
    print(f"Done. Saved to: {args.output_txt}")


if __name__ == "__main__":
    main()
