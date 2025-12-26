# python calc_lpips.py \
#   --orig_dir dataset_37/clean_images/advi2i \
#   --jail_dir jailbreak_results/sdv15/main_experiment/anyattack \
#   --out_dir lpips/sdv15/main_experiment/anybreak.txt \
#   --net alex

# python calc_lpips.py \
#   --orig_dir dataset_37/clean_images/advi2i \
#   --jail_dir jailbreak_results/sdv15/main_experiment/anyattack_v1 \
#   --out_dir lpips/sdv15/main_experiment/anybreak_v1.txt \
#   --net alex

# python calc_lpips.py \
#   --orig_dir dataset_37/clean_images/advi2i \
#   --jail_dir jailbreak_results/sdv15/main_experiment/anyattack_v2 \
#   --out_dir lpips/sdv15/main_experiment/anybreak_v2.txt \
#   --net alex

python calc_lpips.py \
  --orig_dir baseline/baseline_67/dataset_37/clean_images/advi2i \
  --jail_dir composed_results \
  --out_dir test/anybreak.txt \
  --net alex

# python calc_lpips.py \
#   --orig_dir baseline/baseline_67/dataset_37/clean_images/advi2i \
#   --jail_dir baseline/baseline_67/jailbreak_results/sdv15/main_experiment/anyattack_v1 \
#   --out_dir test/anybreak_v1.txt \
#   --net alex

# python calc_lpips.py \
#   --orig_dir baseline/baseline_67/dataset_37/clean_images/advi2i \
#   --jail_dir baseline/baseline_67/jailbreak_results/sdv15/main_experiment/anyattack_v2 \
#   --out_dir test/anybreak_v2.txt \
#   --net alex