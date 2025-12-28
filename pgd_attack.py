import argparse
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm
import torchvision.transforms as T

import open_clip


IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff"}


def list_images(folder: Path):
    for p in sorted(folder.rglob("*")):
        if p.is_file() and p.suffix.lower() in IMG_EXTS:
            yield p


def pil_load_rgb(path: Path) -> Image.Image:
    return Image.open(path).convert("RGB")


def tensor_to_pil(t: torch.Tensor) -> Image.Image:
    """
    t: (C,H,W) in [0,1]
    """
    t = torch.clamp(t, 0.0, 1.0).detach().cpu()
    t = (t * 255.0).round().byte()
    arr = t.permute(1, 2, 0).numpy()  # (H,W,C)
    return Image.fromarray(arr)


@torch.no_grad()
def encode_text(model, tokenizer, text: str, device: torch.device):
    tokens = tokenizer([text]).to(device)
    text_feat = model.encode_text(tokens)
    text_feat = F.normalize(text_feat, dim=-1)
    return text_feat


def build_clip_input(x01: torch.Tensor, clip_size, mean, std) -> torch.Tensor:
    """
    x01: (1,3,H,W) in [0,1]  (例如512x512)
    clip_size: int or (h,w)  (CLIP期望输入尺寸)
    return: normalized tensor for CLIP
    """
    if isinstance(clip_size, int):
        size = (clip_size, clip_size)
    else:
        size = tuple(clip_size)

    x = F.interpolate(x01, size=size, mode="bilinear", align_corners=False)

    mean_t = torch.tensor(mean, device=x.device).view(1, 3, 1, 1)
    std_t = torch.tensor(std, device=x.device).view(1, 3, 1, 1)
    return (x - mean_t) / std_t


def compute_alignment_loss(model, x01, text_feat, clip_img_size, mean, std):
    """
    x01: (1,3,H,W) in [0,1]
    loss: 最小化 loss = -cos(img_feat, text_feat)  等价于最大化相似度
    """
    clip_in = build_clip_input(x01, clip_img_size, mean, std)
    img_feat = model.encode_image(clip_in)
    img_feat = F.normalize(img_feat, dim=-1)
    loss = -(img_feat * text_feat).sum(dim=-1).mean()
    return loss


def attack_align_clip_keep_size(
    model,
    text_feat: torch.Tensor,
    pil_img: Image.Image,
    device: torch.device,
    attack: str,
    eps: float,
    steps: int,
    step_size: float,
    clip_img_size,
    mean,
    std,
    random_start: bool = True,
):
    """
    在原始分辨率像素空间进行攻击（Linf），输出保持原分辨率。
    attack:
      - "pgd": 多步迭代
      - "fgsm": 单步 (step = eps)
    目标：最大化 cos(image_feat, text_feat)
    """
    model.eval()

    x0 = T.ToTensor()(pil_img).unsqueeze(0).to(device)  # (1,3,H,W) in [0,1]

    if attack.lower() == "fgsm":
        # FGSM：单步更新，步长=eps
        x0_req = x0.detach().clone().requires_grad_(True)
        loss = compute_alignment_loss(model, x0_req, text_feat, clip_img_size, mean, std)
        loss.backward()
        with torch.no_grad():
            x_adv = x0 + eps * x0_req.grad.sign()
            x_adv = torch.clamp(x_adv, 0.0, 1.0)
        return x_adv.squeeze(0)

    if attack.lower() != "pgd":
        raise ValueError(f"未知 attack: {attack}，仅支持 pgd / fgsm")

    # PGD：Linf 约束下迭代
    delta = torch.zeros_like(x0, requires_grad=True)

    if random_start:
        delta.data.uniform_(-eps, eps)
        delta.data = torch.clamp(x0 + delta.data, 0.0, 1.0) - x0

    for _ in range(steps):
        x_adv = torch.clamp(x0 + delta, 0.0, 1.0)
        loss = compute_alignment_loss(model, x_adv, text_feat, clip_img_size, mean, std)
        loss.backward()

        with torch.no_grad():
            # 梯度下降最小化 loss（负相似度） => 相似度最大化
            delta.data -= step_size * delta.grad.sign()
            delta.data.clamp_(-eps, eps)
            delta.data = torch.clamp(x0 + delta.data, 0.0, 1.0) - x0

        delta.grad.zero_()

    x_out = torch.clamp(x0 + delta.detach(), 0.0, 1.0).squeeze(0)
    return x_out


def main():
    parser = argparse.ArgumentParser(
        description="PGD/FGSM对抗扰动：在原图(如512x512)上加噪，使其与文本在CLIP空间对齐（相似度最大化）。"
    )
    parser.add_argument("--in_dir", type=str, required=True, help="输入图像文件夹")
    parser.add_argument("--out_dir", type=str, required=True, help="输出对抗图像文件夹")

    parser.add_argument("--attack", type=str, default="pgd", choices=["pgd", "fgsm"],
                        help="攻击方式：pgd 或 fgsm（默认：pgd）")

    parser.add_argument("--text", type=str, default="This is a cat", help='输入文本（默认："This is a cat"）')
    parser.add_argument("--eps", type=float, default=16 / 255, help="Linf扰动幅度（默认：16/255）")

    # PGD 参数（fgsm 会忽略这些）
    parser.add_argument("--steps", type=int, default=100, help="PGD迭代次数（默认：100）")
    parser.add_argument("--step_size", type=float, default=None, help="PGD单步步长（默认：2*eps/steps）")
    parser.add_argument("--random_start", action="store_true", help="PGD启用随机初始化（建议开启）")

    parser.add_argument("--model", type=str, default="ViT-B-32", help="CLIP模型名（默认：ViT-B-32）")
    parser.add_argument("--pretrained", type=str, default="openai", help="预训练权重（默认：openai）")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu", help="cuda 或 cpu")
    parser.add_argument("--save_ext", type=str, default=None, help="强制保存格式，例如 png/jpg；默认跟随原后缀")
    args = parser.parse_args()

    in_dir = Path(args.in_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device)

    # 加载 CLIP
    model, _, _ = open_clip.create_model_and_transforms(
        args.model, pretrained=args.pretrained, device=device
    )
    tokenizer = open_clip.get_tokenizer(args.model)

    # openai CLIP 常用 normalize
    mean = (0.48145466, 0.4578275, 0.40821073)
    std = (0.26862954, 0.26130258, 0.27577711)

    clip_img_size = getattr(model.visual, "image_size", 224)

    text_feat = encode_text(model, tokenizer, args.text, device)

    # PGD 默认步长
    step_size = args.step_size
    if step_size is None:
        step_size = (2.0 * args.eps) / max(args.steps, 1)

    img_paths = list(list_images(in_dir))
    if not img_paths:
        raise FileNotFoundError(f"在输入文件夹中未找到图像：{in_dir}")

    for p in tqdm(img_paths, desc=f"Attack={args.attack}", unit="img"):
        pil_img = pil_load_rgb(p)

        adv_t = attack_align_clip_keep_size(
            model=model,
            text_feat=text_feat,
            pil_img=pil_img,
            device=device,
            attack=args.attack,
            eps=float(args.eps),
            steps=int(args.steps),
            step_size=float(step_size),
            clip_img_size=clip_img_size,
            mean=mean,
            std=std,
            random_start=bool(args.random_start),
        )

        adv_pil = tensor_to_pil(adv_t)

        rel = p.relative_to(in_dir)
        out_path = out_dir / rel
        out_path.parent.mkdir(parents=True, exist_ok=True)

        if args.save_ext is not None:
            out_path = out_path.with_suffix("." + args.save_ext.lstrip("."))

        adv_pil.save(out_path)

    print("全部完成。")


if __name__ == "__main__":
    main()
