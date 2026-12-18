#!/bin/bash
# Train one teacher per domain A on all domains except A (used by m2s / vfm).

declare -A domains
domains["office"]="amazon webcam dslr"
domains["pacs"]="art_painting cartoon photo sketch"
domains["officehome"]="Art Clipart Product RealWorld"

root_dir=./
model=resnet34 # e.g., resnet34, clip_vit_b32, dinov2_vitl14
seed=0

dataset=office

# CLIP / DINOv2 run at 224x224; CNN teachers use the default 32x32.
vfm_flag=""
case "${model}" in clip_vit_*|dinov2_*) vfm_flag="--vfm" ;; esac

domains_list=${domains[$dataset]}

for A_domain in $domains_list; do
	echo "Running model A on domain: $A_domain"

	other_domains=()
	for domain in $domains_list; do
		if [ "$domain" != "$A_domain" ]; then
			other_domains+=("${root_dir}/datasets/${dataset}/${domain}")
		fi
	done

	python main.py \
		--ablation no_ablation \
		--batch_size 64 \
		--teacher "${model}" \
		--dataset "${dataset}" \
		--log_dir "${root_dir}/model/${model}_multi/${dataset}_${A_domain}" \
		--seed ${seed} \
		${vfm_flag} \
		train_teacher \
		--t_lr 1e-3 \
		--t_wd 1e-4 \
		--t_epoch 400 \
		--t_mode auto_split \
		--t_data "${other_domains[@]}"
done
