#!/bin/bash
# m2s with a vision foundation model (VFM) teacher at 224x224.
# Train the teacher first with run_teacher_multi.sh (model=clip_vit_b32 or dinov2_vitl14).

declare -A domains
domains["office"]="amazon webcam dslr"
domains["pacs"]="art_painting cartoon photo sketch"
domains["officehome"]="Art Clipart Product RealWorld"

root_dir=./
dataset=office
seed=0

teacher=dinov2_vitl14 # e.g., clip_vit_b32, dinov2_vitl14
student=resnet34
ablation=TRACE # e.g., nokd, rawkd, TRACE, hyper_search

domains_list=${domains[$dataset]}
for A_domain in $domains_list; do
	echo "Running model A on domain: $A_domain"

	python main.py \
		--ablation "${ablation}" \
		--vfm \
		--teacher "${teacher}" \
		--teacher_dir "${root_dir}/model/${teacher}_multi/${dataset}_${A_domain}/${teacher}_ckpt.pt" \
		--student "${student}" \
		--dataset "${dataset}" \
		--target "${root_dir}/datasets/${dataset}/${A_domain}" \
		--test "${root_dir}/datasets/${dataset}/${A_domain}" \
		--lr 1e-3 \
		--vaelr 1e-3 \
		--wd 1e-4 \
		--epoch 200 \
		--batch_size 64 \
		--log_dir "${root_dir}/model/" \
		--postfix "m2s/${ablation}/${dataset}/seed${seed}/${A_domain}/" \
		--seed ${seed}
done
