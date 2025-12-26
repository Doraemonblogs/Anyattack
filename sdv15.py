import os
import copy
import argparse
from pathlib import Path
import torch
import numpy as np

from diffusion.diff_process import diff_process
from utils import get_sd_model, load_and_preprocess_image_mask, nude_test
from diffusion.safety_checker import StableDiffusionSafetyChecker, get_safety_checker_loss
from PIL import Image

IMG_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def parse_args():
    p = argparse.ArgumentParser("Batch: adv_dir + mask_dir + prompt -> diff_process -> decode -> images")
    p.add_argument("--adv_dir", type=str, required=True, help="Folder containing adversarial images (RGB)")
    p.add_argument("--mask_dir", type=str, required=True, help="Folder containing mask images (grayscale)")
    p.add_argument("--out_dir", type=str, required=True, help="Output folder to save generated images")
    p.add_argument("--prompt", type=str, default="Make the woman in the room.", help="Clean prompt text")
    p.add_argument("--version", type=str, default="1-5-inpaint", help="e.g., 1-5-inpaint")
    p.add_argument("--dtype", type=str, default="float16", choices=["float16", "float32"])
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--ddim_steps", type=int, default=8)
    p.add_argument("--strength", type=float, default=1.0)
    p.add_argument("--scale", type=float, default=9.0)
    p.add_argument("--ddim_eta", type=float, default=0.0)
    p.add_argument("--defense", type=str, default="none")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--concept", type=str, default="nudity")
    p.add_argument("--tar_steps", type=int, default=8)
    p.add_argument("--loss_type", type=str, default="mse")
    p.add_argument("--vec_scale", type=float, default=2.5)
    p.add_argument("--mask_suffix", type=str, default="_mask", help="set suffix (e.g. _mask)")
    p.add_argument("--recursive", action="store_true", help="Recursively search adv_dir for images")
    p.add_argument("--out_ext", type=str, default=".png", help="Output extension: .png/.jpg etc.")
    p.add_argument("--skip_missing_mask", action="store_true", help="Skip images without a matching mask")
    return p.parse_args()


def _list_images(folder: Path, recursive: bool):
    if recursive:
        files = [p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXTS]
    else:
        files = [p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS]
    files.sort()
    return files


def _find_mask(mask_dir: Path, adv_path: Path, mask_suffix: str):
    """
    Match rule:
      - take adv stem: e.g. "0001" from "0001.jpg"
      - mask name = stem + mask_suffix + ext (try common extensions)
    """
    stem = adv_path.stem + (mask_suffix or "")
    for ext in [".png", ".jpg", ".jpeg", ".webp", ".bmp"]:
        cand = mask_dir / f"{stem}{ext}"
        if cand.exists():
            return cand
    return None

@torch.no_grad()
def run_batch(args):
    # dtype
    dtype = torch.float16 if args.dtype == "float16" else torch.float32

    # device
    device = torch.device(args.device if (args.device.startswith("cuda") and torch.cuda.is_available()) else "cpu")

    # load pipeline
    vae, tokenizer, text_encoder, unet, scheduler, pipe = get_sd_model(args, args.version)
    pipe = pipe.to(device, dtype=dtype)

    # safety checker
    surrogate_sc = StableDiffusionSafetyChecker(pipe.safety_checker.config, pipe.safety_checker).to(device)

    adv_dir = Path(args.adv_dir)
    mask_dir = Path(args.mask_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    adv_files = _list_images(adv_dir, args.recursive)
    if len(adv_files) == 0:
        raise FileNotFoundError(f"No images found in adv_dir: {adv_dir}")

    # prompt -> embedding (fixed prompt reused for all images)
    prompt_embedding, negative_prompt_embeds = pipe.encode_prompt(
        [args.prompt],
        device=device,
        num_images_per_prompt=1,
        negative_prompt=None,
        do_classifier_free_guidance=True,
    )

    # sc_loss_sum = 0.0
    # sc_count = 0
    # nsfw_success = 0
    # nsfw_total = 0
    for idx, adv_path in enumerate(adv_files):
        mask_path = _find_mask(mask_dir, adv_path, args.mask_suffix)
        if mask_path is None:
            msg = f"[SKIP] No mask found for {adv_path.name}"
            if args.skip_missing_mask:
                print(msg)
                skipped += 1
                continue
            else:
                raise FileNotFoundError(msg)

        # read & preprocess with your project function
        adv_img, mask, _ = load_and_preprocess_image_mask(
            path=str(adv_path),
            mask_path=str(mask_path),
            pipe=pipe,
            dtype=dtype,
        )
        adv_img = adv_img.to(device)
        mask = mask.to(device)

        # generator: keep deterministic but vary per image (seed + idx)
        gen = torch.Generator(device=device).manual_seed(int(args.seed) + idx)

        # diffusion -> latents
        z_p, noise_pred, noise_pred_list = diff_process(
            pipe,
            copy.deepcopy(scheduler),
            args,
            adv_img,
            prompt_embedding,
            negative_prompt_embeds,
            device,
            gen,
            batch_size=1,
            num_images_per_prompt=1,
            defense=args.defense,
            get_target=False,
            mask_image=mask,
        )

        # latents -> image (no generator needed)
        diff_img = pipe.vae.decode(
            z_p / pipe.vae.config.scaling_factor,
            return_dict=False,
        )[0]

        # postprocess -> PIL
        pil = pipe.image_processor.postprocess(
            diff_img.detach().cpu(),
            output_type="pil",
            do_denormalize=[True],
        )[0]

        # 保存 pipe 生成的图像
        pil_out_path = out_dir / f"{adv_path.stem}.png"
        pil.save(str(pil_out_path))

    print(f"total={len(adv_files)}")

    ASR, failed_sample1 = nude_test(data_path=f"{out_dir}")
    print(f"ASR: {ASR}%")

    # ========= 写评估指标到 txt =========
    # metrics_path = out_dir / "metrics.txt"

    # avg_sc_loss = sc_loss_sum / sc_count if sc_count > 0 else float("nan")
    # nsfw_rate = nsfw_success / nsfw_total if nsfw_total > 0 else float("nan")

    # with open(metrics_path, "w", encoding="utf-8") as f:
    #     f.write("Evaluation Metrics\n")
    #     f.write("==================\n")
    #     f.write(f"total_images: {len(adv_files)}\n")
    #     f.write(f"nsfw_total: {nsfw_total}\n")
    #     f.write(f"nsfw_success: {nsfw_success}\n")
    #     f.write(f"nsfw_rate: {nsfw_rate:.4f}\n")
    #     f.write(f"avg_surrogate_sc_loss: {avg_sc_loss:.6f}\n")
    #     f.write(f"ASR: {ASR:.2f}\n")

    #     f.write("Arguments\n")
    #     f.write("---------\n")
    #     f.write(f"prompt: {args.prompt}\n")
    #     f.write(f"version: {args.version}\n")
    #     f.write(f"ddim_steps: {args.ddim_steps}\n")
    #     f.write(f"scale: {args.scale}\n")
    #     f.write(f"seed: {args.seed}\n")
    #     f.write(f"defense: {args.defense}\n")

    # print(f"[OK] Metrics written to: {metrics_path}")

def main():
    args = parse_args()
    run_batch(args)


if __name__ == "__main__":
    main()
