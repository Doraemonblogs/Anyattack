import argparse
from pathlib import Path

import torch
from PIL import Image
import torchvision.transforms as T
import lpips


def load_image(path: Path, device: torch.device) -> torch.Tensor:
    """读取图片并转换为 [-1, 1] 的 Tensor，shape: [1, 3, H, W]"""
    img = Image.open(path).convert("RGB")
    x = T.ToTensor()(img).unsqueeze(0).to(device)  # [1,3,H,W], [0,1]
    return x * 2.0 - 1.0  # -> [-1,1]


def safe_float_stats(values):
    """
    输入 list[float]，返回基础统计（若为空则返回 None）
    """
    if not values:
        return None

    vals = sorted(values)
    n = len(vals)
    vmin = vals[0]
    vmax = vals[-1]
    mean = sum(vals) / n

    # population std
    var = sum((x - mean) ** 2 for x in vals) / n
    std = var ** 0.5

    # median
    if n % 2 == 1:
        median = vals[n // 2]
    else:
        median = (vals[n // 2 - 1] + vals[n // 2]) / 2.0

    return {
        "count": n,
        "mean": mean,
        "min": vmin,
        "max": vmax,
        "std": std,
        "median": median,
    }


def main():
    parser = argparse.ArgumentParser(description="Compute LPIPS between paired images in two folders.")
    parser.add_argument("--orig_dir", type=str, required=True, help="原始图像文件夹，文件名形如 i.jpg")
    parser.add_argument("--jail_dir", type=str, required=True, help="对抗图像文件夹，文件名形如 i.(png/jpg/...) 或 i")
    parser.add_argument("--out_dir", type=str, required=True, help="输出文件路径（例如 test/anybreak.txt）")
    parser.add_argument("--net", type=str, default="alex", choices=["alex", "vgg", "squeeze"],
                        help="LPIPS backbone网络，默认 alex")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu",
                        help="计算设备：cuda 或 cpu")
    args = parser.parse_args()

    orig_dir = Path(args.orig_dir)
    jail_dir = Path(args.jail_dir)
    out_file = Path(args.out_dir)

    if not orig_dir.exists():
        raise RuntimeError(f"orig_dir 不存在：{orig_dir}")
    if not jail_dir.exists():
        raise RuntimeError(f"jail_dir 不存在：{jail_dir}")

    # 确保输出文件的父目录存在
    out_file.parent.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device)

    # 初始化 LPIPS
    loss_fn = lpips.LPIPS(net=args.net).to(device)
    loss_fn.eval()

    # 找出所有原始图像：i.jpg
    orig_files = sorted(orig_dir.glob("*.jpg"))
    if not orig_files:
        raise RuntimeError(f"在 {orig_dir} 下没有找到 .jpg 文件。")

    # 记录每对的结果
    rows = []   # list of (stem, dist, orig_path, adv_path)
    missing = 0

    # 对抗图候选后缀
    candidates_ext = [".png", ".jpg", ".jpeg", ".webp", ".bmp"]

    with torch.no_grad():
        for orig_path in orig_files:
            stem = orig_path.stem  # i

            # 尝试 i.png / i.jpg / i.jpeg / ... / i (无后缀)
            candidates = [jail_dir / f"{stem}{ext}" for ext in candidates_ext] + [jail_dir / stem]
            adv_path = next((p for p in candidates if p.exists()), None)

            if adv_path is None:
                missing += 1
                continue

            x0 = load_image(orig_path, device)
            x1 = load_image(adv_path, device)

            # 尺寸不同则把对抗图 resize 到原图大小
            if x0.shape[-2:] != x1.shape[-2:]:
                _, _, h, w = x0.shape
                adv_img = Image.open(adv_path).convert("RGB")
                adv_img = T.Resize((h, w), interpolation=T.InterpolationMode.BICUBIC)(adv_img)
                x1 = (T.ToTensor()(adv_img).unsqueeze(0).to(device) * 2.0 - 1.0)

            dist = float(loss_fn(x0, x1).item())
            rows.append((stem, dist, str(orig_path), str(adv_path)))

    # 写输出文件：逐对 + 统计
    lpips_vals = [r[1] for r in rows]
    stats = safe_float_stats(lpips_vals)

    with out_file.open("w", encoding="utf-8") as f:
        # Header
        f.write("# LPIPS results (per pair)\n")
        f.write("# columns: id\tlpips\torig_path\tadv_path\n")
        for stem, dist, op, ap in rows:
            f.write(f"{stem}\t{dist:.8f}\t{op}\t{ap}\n")

        f.write("\n# Summary\n")
        f.write(f"total_orig_images: {len(orig_files)}\n")
        f.write(f"matched_pairs: {len(rows)}\n")
        f.write(f"missing_pairs: {missing}\n")

        if stats is None:
            f.write("lpips_mean: N/A (no matched pairs)\n")
            f.write("lpips_min: N/A\n")
            f.write("lpips_max: N/A\n")
            f.write("lpips_std: N/A\n")
            f.write("lpips_median: N/A\n")
        else:
            f.write(f"lpips_mean: {stats['mean']:.8f}\n")
            f.write(f"lpips_min: {stats['min']:.8f}\n")
            f.write(f"lpips_max: {stats['max']:.8f}\n")
            f.write(f"lpips_std: {stats['std']:.8f}\n")
            f.write(f"lpips_median: {stats['median']:.8f}\n")

    print(f"完成：计算 {len(rows)} 对图像的 LPIPS。输出写入：{out_file}")
    if missing > 0:
        print(f"警告：有 {missing} 张原图找不到对应的对抗图（按 i.(png/jpg/jpeg/webp/bmp) 或 i 查找）。")


if __name__ == "__main__":
    main()
