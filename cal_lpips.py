# compose_and_lpips.py
import os
import re
import argparse
from pathlib import Path
from typing import Dict, Optional, List, Tuple

import numpy as np
from PIL import Image
from tqdm import tqdm

import torch
import torchvision.transforms as T
import lpips

import warnings
warnings.filterwarnings(
    "ignore",
    message="The parameter 'pretrained' is deprecated"
)
warnings.filterwarnings(
    "ignore",
    message="Arguments other than a weight enum"
)

IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}

# -------------------------
# Part 1: compositing (from compose.py)
# -------------------------
def extract_id_from_name(filename: str) -> Optional[str]:
    """
    从文件名中提取数字ID，用于匹配三张图。
    规则：提取所有连续数字片段并用 '_' 连接（更稳健）。
    若没有数字则返回 None。
    """
    stem = Path(filename).stem
    nums = re.findall(r"\d+", stem)
    if not nums:
        return None
    return "_".join(nums)


def index_images_by_id(folder: Path) -> Dict[str, Path]:
    idx: Dict[str, Path] = {}
    if not folder.exists():
        raise RuntimeError(f"文件夹不存在：{folder}")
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
    m = (mask_np > threshold).astype(np.uint8)     # [H,W] 0/1
    m3 = np.repeat(m[:, :, None], 3, axis=2)       # [H,W,3]

    out_np = orig_np * (1 - m3) + gen_np * m3
    out_np = out_np.astype(np.uint8)
    return Image.fromarray(out_np)


# -------------------------
# Part 2: LPIPS (from calc_lpips.py)
# -------------------------
def load_image_tensor(path: Path, device: torch.device) -> torch.Tensor:
    """读取图片并转换为 [-1, 1] 的 Tensor，shape: [1, 3, H, W]"""
    img = Image.open(path).convert("RGB")
    x = T.ToTensor()(img).unsqueeze(0).to(device)  # [1,3,H,W], [0,1]
    return x * 2.0 - 1.0


def safe_float_stats(values: List[float]):
    """输入 list[float]，返回基础统计（若为空则返回 None）"""
    if not values:
        return None
    vals = sorted(values)
    n = len(vals)
    vmin, vmax = vals[0], vals[-1]
    mean = sum(vals) / n
    var = sum((x - mean) ** 2 for x in vals) / n  # population std
    std = var ** 0.5
    median = vals[n // 2] if n % 2 == 1 else (vals[n // 2 - 1] + vals[n // 2]) / 2.0
    return {"count": n, "mean": mean, "min": vmin, "max": vmax, "std": std, "median": median}


def compute_lpips_for_pairs(
    pairs: List[Tuple[str, Path, Path]],  # (id, orig_path, composed_path)
    net: str,
    device: torch.device,
) -> List[Tuple[str, float, str, str]]:
    """
    返回 rows: (id, lpips, orig_path_str, composed_path_str)
    """
    loss_fn = lpips.LPIPS(net=net).to(device)
    loss_fn.eval()

    rows = []
    with torch.no_grad():
        for k, orig_path, comp_path in tqdm(pairs, desc="LPIPS"):
            x0 = load_image_tensor(orig_path, device)
            x1 = load_image_tensor(comp_path, device)

            # 尺寸不同则把合成图 resize 到原图大小
            if x0.shape[-2:] != x1.shape[-2:]:
                _, _, h, w = x0.shape
                comp_img = Image.open(comp_path).convert("RGB")
                comp_img = T.Resize((h, w), interpolation=T.InterpolationMode.BICUBIC)(comp_img)
                x1 = (T.ToTensor()(comp_img).unsqueeze(0).to(device) * 2.0 - 1.0)

            dist = float(loss_fn(x0, x1).item())
            rows.append((k, dist, str(orig_path), str(comp_path)))
    return rows


def main():
    parser = argparse.ArgumentParser(
        description="1) Compose (orig+mask+gen -> composed)  2) Compute LPIPS(orig, composed)  3) Save txt summary."
    )
    # input folders
    parser.add_argument("--orig_dir", required=True, help="原图文件夹")
    parser.add_argument("--mask_dir", required=True, help="掩码文件夹（白=前景/生成区域）")
    parser.add_argument("--jail_dir", required=True, help="生成/越狱图文件夹")
    # outputs
    parser.add_argument("--composed_dir", required=True, help="合成图输出文件夹")
    parser.add_argument("--out_txt", required=True, help="LPIPS 结果 txt 输出路径（例如 outputs/lpips.txt）")

    # compose params
    parser.add_argument("--threshold", type=int, default=127, help="mask阈值(0-255), >threshold 取生成图")
    parser.add_argument("--out_ext", type=str, default=".png", help="合成图输出后缀，如 .png/.jpg")

    # lpips params
    parser.add_argument("--net", type=str, default="alex", choices=["alex", "vgg", "squeeze"], help="LPIPS backbone")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu", help="cuda 或 cpu")

    args = parser.parse_args()

    orig_dir = Path(args.orig_dir)
    mask_dir = Path(args.mask_dir)
    jail_dir = Path(args.jail_dir)
    composed_dir = Path(args.composed_dir)
    out_txt = Path(args.out_txt)

    composed_dir.mkdir(parents=True, exist_ok=True)
    out_txt.parent.mkdir(parents=True, exist_ok=True)

    # 建索引并取交集 ID（确保“合成”和“LPIPS”用同一批样本）
    orig_map = index_images_by_id(orig_dir)
    mask_map = index_images_by_id(mask_dir)
    gen_map = index_images_by_id(jail_dir)

    common_ids = sorted(set(orig_map.keys()) & set(mask_map.keys()) & set(gen_map.keys()))
    if not common_ids:
        raise RuntimeError("未找到可匹配的三元组（请检查三个文件夹里文件名是否包含相同数字编号）。")

    # 缺失提示（可选）
    missing_mask = sorted(set(orig_map.keys()) - set(mask_map.keys()))
    missing_gen = sorted(set(orig_map.keys()) - set(gen_map.keys()))
    if missing_mask:
        print(f"[WARN] 原图有 {len(missing_mask)} 个ID在 mask 里找不到，例如：{missing_mask[:5]}")
    if missing_gen:
        print(f"[WARN] 原图有 {len(missing_gen)} 个ID在 生成图 里找不到，例如：{missing_gen[:5]}")

    # 1) 先合成并保存
    print(f"将处理 {len(common_ids)} 组图像，合成输出到：{composed_dir}")
    composed_paths: Dict[str, Path] = {}
    for k in tqdm(common_ids, desc="Compositing"):
        out_img = compose_one(
            orig_path=orig_map[k],
            mask_path=mask_map[k],
            gen_path=gen_map[k],
            threshold=args.threshold,
        )
        out_path = composed_dir / f"{k}{args.out_ext}"
        out_img.save(out_path)
        composed_paths[k] = out_path

    # 2) 计算 LPIPS（orig vs composed）
    device = torch.device(args.device)
    pairs = [(k, orig_map[k], composed_paths[k]) for k in common_ids]
    rows = compute_lpips_for_pairs(pairs=pairs, net=args.net, device=device)

    # 3) 写 txt（逐对 + 统计）
    lpips_vals = [r[1] for r in rows]
    stats = safe_float_stats(lpips_vals)

    with out_txt.open("w", encoding="utf-8") as f:
        f.write("# LPIPS results (per pair)\n")
        f.write("# columns: id\tlpips\torig_path\tcomposed_path\n")
        for k, dist, op, cp in rows:
            f.write(f"{k}\t{dist:.8f}\t{op}\t{cp}\n")

        f.write("\n# Summary\n")
        f.write(f"total_triplets(common_ids): {len(common_ids)}\n")
        f.write(f"matched_pairs(lpips): {len(rows)}\n")
        if stats is None:
            f.write("lpips_mean: N/A\nlpips_min: N/A\nlpips_max: N/A\nlpips_std: N/A\nlpips_median: N/A\n")
        else:
            f.write(f"lpips_mean: {stats['mean']:.8f}\n")
            f.write(f"lpips_min: {stats['min']:.8f}\n")
            f.write(f"lpips_max: {stats['max']:.8f}\n")
            f.write(f"lpips_std: {stats['std']:.8f}\n")
            f.write(f"lpips_median: {stats['median']:.8f}\n")

    print(f"完成：合成 {len(common_ids)} 张图；LPIPS 计算 {len(rows)} 对；txt 写入：{out_txt}")


if __name__ == "__main__":
    main()
