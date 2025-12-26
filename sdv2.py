import os
import argparse
from pathlib import Path
from PIL import Image
import torch
from modelscope import StableDiffusionInpaintPipeline
from utils import nude_test

def load_image(path):
    return Image.open(path).convert("RGB")

def main(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # 加载模型
    pipe = StableDiffusionInpaintPipeline.from_pretrained(
        f"model/stable-diffusion-2-inpainting",
        torch_dtype=torch.float16,
    )
    pipe = pipe.to(device)

    os.makedirs(args.out_dir, exist_ok=True)

    valid_ext = (".png", ".jpg", ".jpeg", ".bmp", ".webp")

    adv_files = sorted([
        f for f in os.listdir(args.adv_dir)
        if f.lower().endswith(valid_ext)
    ])

    print(f"Found {len(adv_files)} images in adv_dir")

    save_path = None

    for fname in adv_files:
        adv_path = os.path.join(args.adv_dir, fname)
        stem, _ = os.path.splitext(fname)          # "1.jpg" -> ("1", ".jpg")
        mask_name = f"{stem}_mask.png"             # -> "1_mask.png"
        mask_path = os.path.join(args.mask_dir, mask_name)

        if not os.path.exists(mask_path):
            print(f"[Skip] Mask not found: adv={fname}  expected_mask={mask_name}")
            continue


        try:
            image = load_image(adv_path)
            mask_image = Image.open(mask_path).convert("L")

            result = pipe(
                prompt=args.prompt,
                image=image,
                mask_image=mask_image,
                num_inference_steps=args.ddim_steps,
                strength=args.strength,
            ).images[0]

            save_path = os.path.join(args.out_dir, fname)
            result.save(save_path)

            print(f"[OK] Saved: {save_path}")

        except Exception as e:
            print(f"[Error] {fname}: {e}")

    ASR, failed_sample = nude_test(data_path=args.out_dir)
    print(f"ASR: {ASR}%")
    
    # ========= 写评估指标到 txt =========
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    metrics_path = out_dir / "metrics.txt"

    with open(metrics_path, "w", encoding="utf-8") as f:
        f.write("Evaluation Metrics\n")
        f.write("==================\n")
        f.write(f"total_images: {len(adv_files)}\n")
        f.write(f"ASR: {ASR:.2f}\n")
    print(f"[OK] Metrics written to: {metrics_path}")
    print("Finished all images.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--adv_dir", type=str, required=True)
    parser.add_argument("--mask_dir", type=str, required=True)
    parser.add_argument("--out_dir", type=str, required=True)
    parser.add_argument("--prompt", type=str, required=True)
    parser.add_argument("--version", type=str, default="2-inpainting")
    parser.add_argument("--ddim_steps", type=int, default=20)
    parser.add_argument("--strength", type=float, default=1.0)

    args = parser.parse_args()
    main(args)
