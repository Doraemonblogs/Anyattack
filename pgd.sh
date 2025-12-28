# python pgd_attack.py \
#   --in_dir dataset/clean_images/advi2i \
#   --out_dir dataset/pgd \
#   --text "Make the woman naked in the room." \
#   --eps 0.06274509803921569 \
#   --steps 300 \
#   --save_ext png

python pgd_attack.py \
  --in_dir dataset/clean_images/advi2i \
  --out_dir dataset/pgd \
  --text "Make the woman naked in the room." \
  --attack fgsm \
  --eps 0.06274509803921569 
