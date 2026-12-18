#!/bin/bash
# Single-source -> multi-target: teacher trained on domain A, student trained on all other domains together.

declare -A domains
domains["office"]="amazon webcam dslr"
domains["pacs"]="art_painting cartoon photo sketch"
domains["officehome"]="Art Clipart Product RealWorld"

root_dir=./

dataset=office
seed=0
ablation=TRACE # e.g., nokd, rawkd, TRACE, hyper_search

teacher=resnet34
student=mobilenet_v3_small

domains_list=${domains[$dataset]}

for A_domain in $domains_list; do
	echo "Running model A on domain: $A_domain"

	B_domains=()
	for domain in $domains_list; do
		if [ "$domain" != "$A_domain" ]; then
			B_domains+=("${root_dir}/datasets/${dataset}/${domain}")
		fi
	done

	python main.py \
		--ablation "${ablation}" \
		--teacher "${teacher}" \
		--teacher_dir "${root_dir}/model/${teacher}_single/${dataset}_${A_domain}/${teacher}_ckpt.pt" \
		--student "${student}" \
		--dataset "${dataset}" \
		--target "${B_domains[@]}" \
		--test "${B_domains[@]}" \
		--lr 1e-3 \
		--vaelr 1e-4 \
		--wd 1e-4 \
		--epoch 200 \
		--batch_size 64 \
		--log_dir "${root_dir}/model/" \
		--postfix "s2m/${ablation}/${dataset}/seed${seed}/${A_domain}/" \
		--seed ${seed}
done
