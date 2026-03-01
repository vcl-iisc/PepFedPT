python centroids.py  --pretrained_dir checkpoints/imagenet21k_ViT-B_16.npz --model_type ViT-B_16 \
        --partition noniid-labeluni --n_parties 100 --beta 0.01 --cls_num 10 --device cuda:0\
        --batch-size 50 --comm_round 100 --test_round 0 --sample 0.05 --rho 0.9 \
        --dataset cifar-100 --lr 0.1 --epochs 5 --share_blocks 0 --n_prompt 1 --lr_decay 0.998 \
        --grad_clip 1 --fedavg --update_period 10 --moment_centroids 0.5 --centroid_count 3 \
        --cls_loss_layer_end 5 

python centroids.py  --pretrained_dir checkpoints/imagenet21k_ViT-B_16.npz --model_type ViT-B_16 \
       --partition noniid-labeluni --beta 0.01 --device cuda:1  --cls_num 10\
       --batch-size 50 --comm_round 100 --test_round 0 --rho 0.9  --sample 0.025\
       --lr 0.1 --epochs 5 --share_blocks 0 --n_prompt 5 --lr_decay 0.998 \
        --grad_clip 1 --fedavg --centroid_count 3 --temp 0.05 --update_period 10 \
        --dataset tiny_imagenet --init_seed 10  

python centroids.py  --pretrained_dir checkpoints/imagenet21k_ViT-B_16.npz --model_type ViT-B_16 \
        --partition noniid-labeluni --beta 0.01 --device cuda:0 \
        --batch-size 50 --comm_round 50 --test_round 0 --rho 0.9 \
        --lr 0.1 --epochs 5 --share_blocks 0 --n_prompt 1 --lr_decay 0.998 \
        --grad_clip 1 --fedavg --dataset domainnet --centroid_count 3 \
        --init_seed 10    

python centroids.py  --pretrained_dir checkpoints/imagenet21k_ViT-B_16.npz --model_type ViT-B_16 \
        --partition noniid-labeluni --n_parties 1018 --beta 0.01 --cls_num 10 --device cuda:1\
        --batch-size 50 --comm_round 1000 --test_round 0 --sample 0.01 --rho 0.9  \
        --dataset iNat --lr 0.1 --epochs 2 --share_blocks 0 --n_prompt 1  --lr_decay 0.998 \
        --lr_decay 0.998 --grad_clip 1 --fedavg --centroid_count 3 --temp 0.05 \
        --grad_clip 1 --update_period 10 --init_seed 10