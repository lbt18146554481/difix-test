# # seq=${'scene-0681', "scene-0101", "scene-0781" ,"scene-0650", "scene-0752", "scene-0913"}
# seq ="scene-0714"
# datadir="/root/autodl-tmp/HUGSIM/output/nusc_scene"
# modeldir="/root/autodl-tmp/HUGSIM/scene_reconstruction"
# input_path=${datadir}/${seq}
# output_path=${modeldir}/${seq}
# mkdir -p ${output_path}
# CUDA_VISIBLE_DEVICES=0 \
# python -u train_ground.py --data_cfg ./configs/nusc.yaml \
#         --source_path ${input_path} --model_path ${output_path}
# CUDA_VISIBLE_DEVICES=0\
# python -u train.py --data_cfg ./configs/nusc.yaml \
#         --source_path ${input_path} --model_path ${output_path}

#!/bin/bash

# Method 2: Multiple sequences
seqs=('scene-0868' 'scene-0305' 'scene-0684' 'scene-0784' 'scene-0508' 'scene-0389')
datadir="/root/autodl-tmp/HUGSIM/output/nusc_scene"
modeldir="/root/autodl-tmp/HUGSIM/scene_reconstruction"


for seq in "${seqs[@]}"; do
    echo "Processing ${seq}..."
    input_path=${datadir}/${seq}
    output_path=${modeldir}/${seq}
    mkdir -p ${output_path}
    
    CUDA_VISIBLE_DEVICES=0 \
    python -u train_ground.py --data_cfg ./configs/nusc.yaml \
            --source_path ${input_path} --model_path ${output_path}
    
    CUDA_VISIBLE_DEVICES=0 \
    python -u train.py --data_cfg ./configs/nusc.yaml \
            --source_path ${input_path} --model_path ${output_path}
    
    echo "Finished ${seq}"
done




# #!/bin/bash

# seqs=('scene-0714' 'scene-0504' 'scene-0700' 'scene-0073' 'scene-0218' 
#       'scene-0911' 'scene-0537' 'scene-0868' 'scene-0305' 'scene-0684'
#       'scene-0784' 'scene-0508' 'scene-0389' 'scene-0286' 'scene-0651'
#       'scene-0639' 'scene-0592' 'scene-0290' 'scene-0062')

# datadir="/root/autodl-tmp/HUGSIM/output/nusc_scene"
# modeldir="/root/autodl-tmp/HUGSIM/scene_reconstruction"

# # 函数：在指定GPU上处理一个场景
# process_scene() {
#     local seq=$1
#     local gpu=$2
#     echo "[GPU ${gpu}] 开始处理 ${seq}"
#     input_path=${datadir}/${seq}
#     output_path=${modeldir}/${seq}
#     mkdir -p ${output_path}
    
#     # 只使用一张GPU
#     CUDA_VISIBLE_DEVICES=${gpu} \
#     python -u train_ground.py --data_cfg ./configs/nusc.yaml \
#             --source_path ${input_path} --model_path ${output_path}
    
#     CUDA_VISIBLE_DEVICES=${gpu} \
#     python -u train.py --data_cfg ./configs/nusc.yaml \
#             --source_path ${input_path} --model_path ${output_path}
    
#     echo "[GPU ${gpu}] 完成 ${seq}"
# }
# export -f process_scene

# # 并行执行：4个场景同时处理，每个场景独占一张GPU
# # 使用 GNU parallel 或手动管理
# gpu_list=(0 1 2 3)
# job_count=0
# for seq in "${seqs[@]}"; do
#     gpu=${gpu_list[$((job_count % 4))]}
#     process_scene "${seq}" ${gpu} &
#     ((job_count++))
    
#     # 每启动4个任务，等待一批完成（可选）
#     if [ $((job_count % 4)) -eq 0 ]; then
#         wait
#     fi
# done
# wait
# echo "所有场景处理完成"