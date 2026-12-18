#!/bin/bash
# Single-source -> single-target: teacher trained on domain A, student trained on domain B (B != A).

declare -A domains
domains["office"]="amazon webcam dslr"
domains["pacs"]="art_painting cartoon photo sketch"
domains["officehome"]="Art Clipart Product RealWorld"
domains["visda"]="validation train"

root_dir=./

dataset=office
seed=0
ablation=TRACE # e.g., nokd, rawkd, TRACE, hyper_search

teacher=resnet34
student=mobilenet_v3_small

domains_list=${domains[$dataset]}
for A_domain in $domains_list; do
	echo "Running model A on domain: $A_domain"

	for B_domain in $domains_list; do
		if [ "$A_domain" != "$B_domain" ]; then
			echo "Running model B on domain: $B_domain (A_domain was $A_domain)"

			python main.py \
				--ablation "${ablation}" \
				--teacher "${teacher}" \
				--teacher_dir "${root_dir}/model/${teacher}_single/${dataset}_${A_domain}/${teacher}_ckpt.pt" \
				--student "${student}" \
				--dataset "${dataset}" \
				--target "${root_dir}/datasets/${dataset}/${B_domain}" \
				--test "${root_dir}/datasets/${dataset}/${B_domain}" \
				--lr 1e-3 \
				--vaelr 1e-3 \
				--wd 1e-4 \
				--epoch 200 \
				--batch_size 64 \
				--log_dir "${root_dir}/model/" \
				--postfix "s2s/${ablation}/${dataset}/seed${seed}/${A_domain}/${B_domain}" \
				--seed ${seed}
		fi
	done
done
