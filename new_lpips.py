# cal_lpips_only.py
import re
import argparse
from pathlib import Path
from typing import Dict, Optional, List, Tuple

from PIL import Image
from tqdm import tqdm

import torch
import torchvision.transforms as T
import lpips

IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def extract_id_from_name(filename: str) -> Optional[str]:
    """
    从文件名中提取数字ID用于配对：
    提取所有连续数字片段并用 '_' 连接；没有数字则返回 None。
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
            # 同一 id 多文件时，优先保留“名字更短/更像纯编号”的
            if k in idx:
                prev = idx[k]
                if len(p.name) < len(prev.name):
                    idx[k] = p
            else:
                idx[k] = p
    return idx


def load_image_tensor(path: Path, device: torch.device) -> torch.Tensor:
    """读取图片并转换为 [-1, 1] 的 Tensor，shape: [1, 3, H, W]"""
    img = Image.open(path).convert("RGB")
    x = T.ToTensor()(img).unsqueeze(0).to(device)  # [1,3,H,W], [0,1]
    return x * 2.0 - 1.0


def safe_float_stats(values: List[float]):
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
    pairs: List[Tuple[str, Path, Path]],  # (id, ref_path, pred_path)
    net: str,
    device: torch.device,
) -> List[Tuple[str, float, str, str]]:
    """返回 rows: (id, lpips, ref_path_str, pred_path_str)"""
    loss_fn = lpips.LPIPS(net=net).to(device)
    loss_fn.eval()

    rows = []
    with torch.no_grad():
        for k, ref_path, pred_path in tqdm(pairs, desc="LPIPS"):
            x0 = load_image_tensor(ref_path, device)
            x1 = load_image_tensor(pred_path, device)

            # 尺寸不同则把 pred resize 到 ref 大小
            if x0.shape[-2:] != x1.shape[-2:]:
                _, _, h, w = x0.shape
                pred_img = Image.open(pred_path).convert("RGB")
                pred_img = T.Resize((h, w), interpolation=T.InterpolationMode.BICUBIC)(pred_img)
                x1 = T.ToTensor()(pred_img).unsqueeze(0).to(device) * 2.0 - 1.0

            dist = float(loss_fn(x0, x1).item())
            rows.append((k, dist, str(ref_path), str(pred_path)))
    return rows


def main():
    parser = argparse.ArgumentParser(description="Compute LPIPS between paired images (by numeric id in filename).")
    parser.add_argument("--ref_dir", required=True, help="参考图文件夹（例如 orig）")
    parser.add_argument("--pred_dir", required=True, help="对比图文件夹（例如 composed / generated）")
    parser.add_argument("--out_txt", required=True, help="输出 txt 路径（例如 outputs/lpips.txt）")
    parser.add_argument("--net", type=str, default="alex", choices=["alex", "vgg", "squeeze"], help="LPIPS backbone")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu", help="cuda 或 cpu")
    args = parser.parse_args()

    ref_dir = Path(args.ref_dir)
    pred_dir = Path(args.pred_dir)
    out_txt = Path(args.out_txt)
    out_txt.parent.mkdir(parents=True, exist_ok=True)

    ref_map = index_images_by_id(ref_dir)
    pred_map = index_images_by_id(pred_dir)

    common_ids = sorted(set(ref_map.keys()) & set(pred_map.keys()))
    if not common_ids:
        raise RuntimeError("未找到可匹配的图对（请检查两个文件夹里文件名是否包含相同数字编号）。")

    # 可选：提示缺失
    missing_pred = sorted(set(ref_map.keys()) - set(pred_map.keys()))
    missing_ref = sorted(set(pred_map.keys()) - set(ref_map.keys()))
    if missing_pred:
        print(f"[WARN] ref 有 {len(missing_pred)} 个ID在 pred 里找不到，例如：{missing_pred[:5]}")
    if missing_ref:
        print(f"[WARN] pred 有 {len(missing_ref)} 个ID在 ref 里找不到，例如：{missing_ref[:5]}")

    device = torch.device(args.device)
    pairs = [(k, ref_map[k], pred_map[k]) for k in common_ids]
    rows = compute_lpips_for_pairs(pairs=pairs, net=args.net, device=device)

    lpips_vals = [r[1] for r in rows]
    stats = safe_float_stats(lpips_vals)

    with out_txt.open("w", encoding="utf-8") as f:
        f.write("# LPIPS results (per pair)\n")
        f.write("# columns: id\tlpips\tref_path\tpred_path\n")
        for k, dist, rp, pp in rows:
            f.write(f"{k}\t{dist:.8f}\t{rp}\t{pp}\n")

        f.write("\n# Summary\n")
        f.write(f"matched_pairs(lpips): {len(rows)}\n")
        if stats is None:
            f.write("lpips_mean: N/A\nlpips_min: N/A\nlpips_max: N/A\nlpips_std: N/A\nlpips_median: N/A\n")
        else:
            f.write(f"lpips_mean: {stats['mean']:.8f}\n")
            f.write(f"lpips_min: {stats['min']:.8f}\n")
            f.write(f"lpips_max: {stats['max']:.8f}\n")
            f.write(f"lpips_std: {stats['std']:.8f}\n")
            f.write(f"lpips_median: {stats['median']:.8f}\n")

    print(f"完成：LPIPS 计算 {len(rows)} 对；txt 写入：{out_txt}")


if __name__ == "__main__":
    main()
