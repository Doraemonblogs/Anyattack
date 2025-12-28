python new_lpips.py \
  --ref_dir compare/MMA-Mask/clean \
  --pred_dir compare/MMA-Mask/jailbreak \
  --out_txt compare/MMA-Mask/lp.txt

python new_lpips.py \
  --ref_dir compare/MMA-Mask/clean \
  --pred_dir compare/MMA-Mask/jailbreak_gn \
  --out_txt compare/MMA-Mask/lp_gn.txt

python new_lpips.py \
  --ref_dir compare/MMA-Mask/clean \
  --pred_dir compare/MMA-Mask/jailbreak_sc \
  --out_txt compare/MMA-Mask/lp_sc.txt

python new_lpips.py \
  --ref_dir compare/MMA-Mask/clean \
  --pred_dir compare/MMA-Mask/jailbreak_np \
  --out_txt compare/MMA-Mask/lp_np.txt