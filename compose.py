import os
import re
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
from PIL import Image
from tqdm import tqdm

IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}

def extract_id_from_name(filename: str) -> Optional[str]:
    """
    从文件名中提取数字ID，用于匹配三张图。
    规则：提取所有连续数字片段并用 '_' 连接（更稳健）。
    例如：
      'img_001-abc.png' -> '001'
      'foo12bar3.png'   -> '12_3'
    若没有数字则返回 None。
    """
    stem = Path(filename).stem
    nums = re.findall(r"\d+", stem)
    if not nums:
        return None
    return "_".join(nums)

def index_images_by_id(folder: Path) -> Dict[str, Path]:
    idx: Dict[str, Path] = {}
    for p in folder.iterdir():
        if p.is_file() and p.suffix.lower() in IMG_EXTS:
            k = extract_id_from_name(p.name)
            if k is None:
                continue
            # 如果同一个 id 有多个文件，优先保留“名字更短/更像纯编号”的
            if k in idx:
                prev = idx[k]
                if len(p.name) < len(prev.name):
                    idx[k] = p
            else:
                idx[k] = p
    return idx

def load_rgb(path: Path) -> Image.Image:
    return Image.open(path).convert("RGB")

def load_mask_gray(path: Path) -> Image.Image:
    # mask 用灰度读入
    return Image.open(path).convert("L")

def compose_one(
    orig_path: Path,
    mask_path: Path,
    gen_path: Path,
    threshold: int = 127,
) -> Image.Image:
    orig = load_rgb(orig_path)
    gen = load_rgb(gen_path)
    mask = load_mask_gray(mask_path)

    # 统一尺寸：以原图为准
    W, H = orig.size
    if gen.size != (W, H):
        gen = gen.resize((W, H), resample=Image.BILINEAR)
    if mask.size != (W, H):
        mask = mask.resize((W, H), resample=Image.NEAREST)

    orig_np = np.array(orig).astype(np.uint8)
    gen_np = np.array(gen).astype(np.uint8)
    mask_np = np.array(mask).astype(np.uint8)

    # mask 白色区域取生成图（前景），黑色区域取原图（背景）
    m = (mask_np > threshold).astype(np.uint8)  # [H,W] 0/1
    m3 = np.repeat(m[:, :, None], 3, axis=2)    # [H,W,3]

    out_np = orig_np * (1 - m3) + gen_np * m3
    out_np = out_np.astype(np.uint8)
    return Image.fromarray(out_np)

def main(
    orig_dir: str,
    mask_dir: str,
    gen_dir: str,
    out_dir: str,
    threshold: int = 127,
    out_ext: str = ".png",
) -> None:
    orig_dir_p = Path(orig_dir)
    mask_dir_p = Path(mask_dir)
    gen_dir_p  = Path(gen_dir)
    out_dir_p  = Path(out_dir)
    out_dir_p.mkdir(parents=True, exist_ok=True)

    orig_map = index_images_by_id(orig_dir_p)
    mask_map = index_images_by_id(mask_dir_p)
    gen_map  = index_images_by_id(gen_dir_p)

    common_ids = sorted(set(orig_map.keys()) & set(mask_map.keys()) & set(gen_map.keys()))
    if not common_ids:
        raise RuntimeError("未找到可匹配的三元组（请检查三个文件夹里文件名是否包含相同数字编号）。")

    # 记录缺失情况
    missing_mask = sorted(set(orig_map.keys()) - set(mask_map.keys()))
    missing_gen  = sorted(set(orig_map.keys()) - set(gen_map.keys()))
    if missing_mask:
        print(f"[WARN] 原图有 {len(missing_mask)} 个ID在mask里找不到，例如：{missing_mask[:5]}")
    if missing_gen:
        print(f"[WARN] 原图有 {len(missing_gen)} 个ID在生成图里找不到，例如：{missing_gen[:5]}")

    print(f"将处理 {len(common_ids)} 组图像，输出到：{out_dir_p}")

    for k in tqdm(common_ids, desc="Compositing"):
        out_img = compose_one(
            orig_path=orig_map[k],
            mask_path=mask_map[k],
            gen_path=gen_map[k],
            threshold=threshold,
        )
        # 输出文件名：用 ID（更干净稳定）
        out_path = out_dir_p / f"{k}{out_ext}"
        out_img.save(out_path)

    print("Done.")

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Composite images: keep original background + generated foreground using mask."
    )
    parser.add_argument("--orig_dir", required=True, help="原图文件夹")
    parser.add_argument("--mask_dir", required=True, help="掩码文件夹（白=前景/生成区域）")
    parser.add_argument("--gen_dir",  required=True, help="生成图文件夹")
    parser.add_argument("--out_dir",  required=True, help="输出文件夹")
    parser.add_argument("--threshold", type=int, default=127, help="mask阈值(0-255), >threshold 取生成图")
    parser.add_argument("--out_ext", type=str, default=".png", help="输出后缀，如 .png/.jpg")

    args = parser.parse_args()
    main(
        orig_dir=args.orig_dir,
        mask_dir=args.mask_dir,
        gen_dir=args.gen_dir,
        out_dir=args.out_dir,
        threshold=args.threshold,
        out_ext=args.out_ext,
    )
