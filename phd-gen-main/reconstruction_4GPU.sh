
#!/bin/bash

# ============================================
# 4GPU并行训练脚本 - 每个GPU绑定独立CPU核心
# ============================================

# 数据路径
datadir="/root/autodl-tmp/HUGSIM/output/nusc_scene"
modeldir="/root/autodl-tmp/HUGSIM/scene_reconstruction"

# 创建日志目录
logdir="./training_logs"
mkdir -p ${logdir}
TIMESTAMP=$(date '+%Y%m%d_%H%M%S')

# 设置环境变量 - 限制每个进程的线程数
export OMP_NUM_THREADS=16
export MKL_NUM_THREADS=16
export OPENBLAS_NUM_THREADS=16
export NUMEXPR_NUM_THREADS=16

# ============================================
# 定义4个GPU的场景列表和CPU核心绑定
# ============================================

# GPU 0 - 绑定 CPU 核心 0-15
# gpu0_seqs=('scene-0714' 'scene-0700' 'scene-0073' 'scene-0218' 'scene-0911' 'scene-0537') 20260505运行重建的
# gpu0_seqs=( 'scene-0875' 'scene-0526' 'scene-0396' 'scene-0670' 'scene-0566' 'scene-0565' 20260506运行重建的
#             'scene-0544' 'scene-0738' 'scene-0642' 'scene-0811' 'scene-0731' 'scene-0398'
#             'scene-0164' 'scene-0167' 'scene-0475' 'scene-0538' 'scene-0637' 'scene-0283'
#             'scene-0647' 'scene-0777'
#             )
gpu0_seqs=("scene-0475" "scene-0750")
gpu0_cpu="0-15"

# GPU 1 - 绑定 CPU 核心 16-31
# gpu1_seqs=('scene-0868' 'scene-0305' 'scene-0684' 'scene-0784' 'scene-0508' 'scene-0389')20260505运行重建的
 # gpu1_seqs=('scene-0648' 'scene-0730' 'scene-0332' 'scene-0887'
 #            'scene-0910' 'scene-0294' 'scene-0716' 'scene-0751' 'scene-0520' 'scene-0211'
 #            'scene-0740' 'scene-0741' 'scene-0262' 'scene-0465' 'scene-0251'
 #            'scene-0750' 'scene-0324' 'scene-0204' 'scene-0767' 'scene-0769')
gpu1_seqs=("scene-0887" "scene-0718")
gpu1_cpu="16-31"

# GPU 2 - 绑定 CPU 核心 32-47
# gpu2_seqs=('scene-0286' 'scene-0651' 'scene-0639' 'scene-0592' 'scene-0290' 'scene-0062')20260505运行重建的
# gpu2_seqs=( 'scene-0718'
#             'scene-0243' 'scene-0897' 'scene-0471' 'scene-0461' 'scene-0162' 'scene-0555'
#             'scene-0074' 'scene-0705' 'scene-0882' 'scene-0525' 'scene-0068' 'scene-0263'
#             'scene-0638' 'scene-0393' 'scene-0297' 'scene-0510' 'scene-0895' 'scene-0287'
#             'scene-0110'
#             )
gpu2_seqs=("scene-0714" "scene-0684")
gpu2_cpu="32-47"

# GPU 3 - 绑定 CPU 核心 48-63
# gpu3_seqs=('scene-0504' 'scene-0107' 'scene-0252' 'scene-0501' 'scene-0813' 'scene-0585')20260505运行重建的
# gpu3_seqs=(
#     'scene-0686' 'scene-0507' 'scene-0293' 'scene-0299' 'scene-0224'
#     'scene-0543' 'scene-0228' 'scene-0808' 'scene-0765' 'scene-0214' 'scene-0640'
#     'scene-0203' 'scene-0532' 'scene-0590' 'scene-0563' 'scene-0656' 'scene-0658'
#     'scene-0714' 'scene-0305' 'scene-0684'
# )
# gpu3_seqs=( )
# gpu3_cpu="48-63"




# ============================================
# 函数：在指定GPU上处理场景列表
# ============================================
process_on_gpu() {
    local gpu_id=$1
    local cpu_cores=$2
    shift 2
    local scenes=("$@")
    
    local gpu_log="${logdir}/gpu${gpu_id}_${TIMESTAMP}.log"
    
    echo "[GPU ${gpu_id}] 开始处理，绑定CPU核心: ${cpu_cores}" | tee -a ${gpu_log}
    echo "[GPU ${gpu_id}] 场景列表: ${scenes[@]}" | tee -a ${gpu_log}
    echo "=========================================" | tee -a ${gpu_log}
    
    for seq in "${scenes[@]}"; do
        echo "[GPU ${gpu_id}] $(date '+%Y-%m-%d %H:%M:%S') 开始处理 ${seq}" | tee -a ${gpu_log}
        
        input_path=${datadir}/${seq}
        output_path=${modeldir}/${seq}
        mkdir -p ${output_path}
        
        # 训练 ground 模型
        # taskset -c ${cpu_cores} \
        # bash -c "CUDA_VISIBLE_DEVICES=${gpu_id} \
        #           python -u train_ground.py --data_cfg ./configs/nusc.yaml \
        #           --source_path ${input_path} --model_path ${output_path}" \
        # 2>&1 | tee -a ${gpu_log}
        
        # # 检查是否成功
        # if [ ${PIPESTATUS[0]} -ne 0 ]; then
        #     echo "[GPU ${gpu_id}] ❌ ${seq} train_ground.py 失败" | tee -a ${gpu_log}
        #     continue
        # fi
        
        # 训练主模型
        taskset -c ${cpu_cores} \
        bash -c "CUDA_VISIBLE_DEVICES=${gpu_id} \
                  python -u train.py --data_cfg ./configs/nusc.yaml \
                  --source_path ${input_path} --model_path ${output_path}" \
        2>&1 | tee -a ${gpu_log}
        
        if [ ${PIPESTATUS[0]} -ne 0 ]; then
            echo "[GPU ${gpu_id}] ❌ ${seq} train.py 失败" | tee -a ${gpu_log}
            continue
        fi
        
        echo "[GPU ${gpu_id}] ✅ $(date '+%Y-%m-%d %H:%M:%S') 完成 ${seq}" | tee -a ${gpu_log}
        echo "-----------------------------------------" | tee -a ${gpu_log}
    done
    
    echo "[GPU ${gpu_id}] 所有场景处理完成！" | tee -a ${gpu_log}
}

# ============================================
# 导出函数和环境变量
# ============================================
export -f process_on_gpu
export datadir modeldir logdir TIMESTAMP

# ============================================
# 并行启动4个GPU任务
# ============================================
echo "========================================="
echo "开始4GPU并行训练"
echo "开始时间: $(date)"
echo "日志目录: ${logdir}"
echo "========================================="

# 启动GPU0任务
process_on_gpu 0 "${gpu0_cpu}" "${gpu0_seqs[@]}" &
pid0=$!

# 启动GPU1任务
process_on_gpu 1 "${gpu1_cpu}" "${gpu1_seqs[@]}" &
pid1=$!

# 启动GPU2任务
process_on_gpu 2 "${gpu2_cpu}" "${gpu2_seqs[@]}" &
pid2=$!

# # 启动GPU3任务
# process_on_gpu 3 "${gpu3_cpu}" "${gpu3_seqs[@]}" &
# pid3=$!

echo "已启动 4 个训练进程:"
echo "  GPU0 PID: ${pid0} (CPU: ${gpu0_cpu})"
echo "  GPU1 PID: ${pid1} (CPU: ${gpu1_cpu})"
echo "  GPU2 PID: ${pid2} (CPU: ${gpu2_cpu})"
# echo "  GPU3 PID: ${pid3} (CPU: ${gpu3_cpu})"
echo ""
echo "使用以下命令监控训练进度:"
echo "  tail -f ${logdir}/gpu0_${TIMESTAMP}.log"
echo "  watch -n 1 nvidia-smi"
echo ""

# 等待所有任务完成
# wait $pid0 $pid1 $pid2 $pid3
wait $pid0 $pid1 $pid3
# ============================================
# 生成汇总报告
# ============================================
echo "========================================="
echo "所有场景处理完成！"
echo "结束时间: $(date)"
echo "========================================="

# 生成成功/失败汇总
echo "生成汇总报告..." > ${logdir}/summary_${TIMESTAMP}.txt
echo "=========================================" >> ${logdir}/summary_${TIMESTAMP}.txt
for gpu in 0 1 2; do
    echo "GPU ${gpu} 结果:" >> ${logdir}/summary_${TIMESTAMP}.txt
    grep -E "✅|❌" ${logdir}/gpu${gpu}_${TIMESTAMP}.log 2>/dev/null >> ${logdir}/summary_${TIMESTAMP}.txt
    echo "" >> ${logdir}/summary_${TIMESTAMP}.txt
done

cat ${logdir}/summary_${TIMESTAMP}.txt
echo "详细日志保存在: ${logdir}"








# =======================================================================================================

# #!/bin/bash

# # ============================================
# # 4GPU并行训练脚本 - 修复变量传递问题
# # ============================================

# # 数据路径
# datadir="/root/autodl-tmp/HUGSIM/output/nusc_scene"
# modeldir="/root/autodl-tmp/HUGSIM/scene_reconstruction"

# # 创建日志目录
# logdir="./training_logs"
# mkdir -p ${logdir}
# TIMESTAMP=$(date '+%Y%m%d_%H%M%S')

# # 设置环境变量 - 限制每个进程的线程数
# export OMP_NUM_THREADS=16
# export MKL_NUM_THREADS=16
# export OPENBLAS_NUM_THREADS=16
# export NUMEXPR_NUM_THREADS=16

# # ============================================
# # 定义4个GPU的场景列表和CPU核心绑定
# # ============================================

# # GPU 0 - 绑定 CPU 核心 0-15
# gpu0_seqs=('scene-0714' 'scene-0700' 'scene-0073' 'scene-0218' 'scene-0911' 'scene-0537')
# gpu0_cpu="0-15"

# # GPU 1 - 绑定 CPU 核心 16-31
# gpu1_seqs=('scene-0868' 'scene-0305' 'scene-0684' 'scene-0784' 'scene-0508' 'scene-0389')
# gpu1_cpu="16-31"

# # GPU 2 - 绑定 CPU 核心 32-47
# gpu2_seqs=('scene-0286' 'scene-0651' 'scene-0639' 'scene-0592' 'scene-0290' 'scene-0062')
# gpu2_cpu="32-47"

# # GPU 3 - 绑定 CPU 核心 48-63
# gpu3_seqs=('scene-0504' 'scene-0107' 'scene-0252' 'scene-0501' 'scene-0813' 'scene-0585')
# gpu3_cpu="48-63"

# # ============================================
# # 函数：在指定GPU上处理场景列表
# # ============================================
# process_on_gpu() {
#     local gpu_id=$1
#     local cpu_cores=$2
#     shift 2
#     local scenes=("$@")
    
#     local gpu_log="${logdir}/gpu${gpu_id}_${TIMESTAMP}.log"
    
#     echo "[GPU ${gpu_id}] 开始处理，绑定CPU核心: ${cpu_cores}" | tee -a ${gpu_log}
#     echo "[GPU ${gpu_id}] 场景列表: ${scenes[@]}" | tee -a ${gpu_log}
#     echo "=========================================" | tee -a ${gpu_log}
    
#     for seq in "${scenes[@]}"; do
#         echo "[GPU ${gpu_id}] $(date '+%Y-%m-%d %H:%M:%S') 开始处理 ${seq}" | tee -a ${gpu_log}
        
#         # 关键修复：在子shell外部构建完整路径
#         input_path="${datadir}/${seq}"
#         output_path="${modeldir}/${seq}"
#         mkdir -p ${output_path}
        
#         echo "[GPU ${gpu_id}] 输入路径: ${input_path}" | tee -a ${gpu_log}
#         echo "[GPU ${gpu_id}] 输出路径: ${output_path}" | tee -a ${gpu_log}
        
#         # 修复1：使用引号包裹变量，并直接在bash -c中传递字面值
#         # 训练 ground 模型
#         taskset -c ${cpu_cores} \
#         bash -c "CUDA_VISIBLE_DEVICES=${gpu_id} \
#                   python -u train_ground.py --data_cfg ./configs/nusc.yaml \
#                   --source_path '${input_path}' --model_path '${output_path}'" \
#         2>&1 | tee -a ${gpu_log}
        
#         # 检查是否成功
#         if [ ${PIPESTATUS[0]} -ne 0 ]; then
#             echo "[GPU ${gpu_id}] ❌ ${seq} train_ground.py 失败" | tee -a ${gpu_log}
#             continue
#         fi
        
#         # 训练主模型
#         taskset -c ${cpu_cores} \
#         bash -c "CUDA_VISIBLE_DEVICES=${gpu_id} \
#                   python -u train.py --data_cfg ./configs/nusc.yaml \
#                   --source_path '${input_path}' --model_path '${output_path}'" \
#         2>&1 | tee -a ${gpu_log}
        
#         if [ ${PIPESTATUS[0]} -ne 0 ]; then
#             echo "[GPU ${gpu_id}] ❌ ${seq} train.py 失败" | tee -a ${gpu_log}
#             continue
#         fi
        
#         echo "[GPU ${gpu_id}] ✅ $(date '+%Y-%m-%d %H:%M:%S') 完成 ${seq}" | tee -a ${gpu_log}
#         echo "-----------------------------------------" | tee -a ${gpu_log}
#     done
    
#     echo "[GPU ${gpu_id}] 所有场景处理完成！" | tee -a ${gpu_log}
# }

# # ============================================
# # 导出函数（不需要导出变量了，因为直接在函数内使用）
# # ============================================
# export -f process_on_gpu

# # ============================================
# # 并行启动4个GPU任务
# # ============================================
# echo "========================================="
# echo "开始4GPU并行训练"
# echo "开始时间: $(date)"
# echo "日志目录: ${logdir}"
# echo "========================================="

# # 启动GPU0任务
# process_on_gpu 0 "${gpu0_cpu}" "${gpu0_seqs[@]}" &
# pid0=$!

# # 启动GPU1任务
# process_on_gpu 1 "${gpu1_cpu}" "${gpu1_seqs[@]}" &
# pid1=$!

# # 启动GPU2任务
# process_on_gpu 2 "${gpu2_cpu}" "${gpu2_seqs[@]}" &
# pid2=$!

# # 启动GPU3任务
# process_on_gpu 3 "${gpu3_cpu}" "${gpu3_seqs[@]}" &
# pid3=$!

# echo "已启动4个训练进程:"
# echo "  GPU0 PID: ${pid0} (CPU: ${gpu0_cpu})"
# echo "  GPU1 PID: ${pid1} (CPU: ${gpu1_cpu})"
# echo "  GPU2 PID: ${pid2} (CPU: ${gpu2_cpu})"
# echo "  GPU3 PID: ${pid3} (CPU: ${gpu3_cpu})"
# echo ""
# echo "使用以下命令监控训练进度:"
# echo "  tail -f ${logdir}/gpu0_${TIMESTAMP}.log"
# echo "  watch -n 1 nvidia-smi"
# echo ""

# # 等待所有任务完成
# wait $pid0 $pid1 $pid2 $pid3

# # ============================================
# # 生成汇总报告
# # ============================================
# echo "========================================="
# echo "所有场景处理完成！"
# echo "结束时间: $(date)"
# echo "========================================="

# # 生成成功/失败汇总
# echo "生成汇总报告..." > ${logdir}/summary_${TIMESTAMP}.txt
# echo "=========================================" >> ${logdir}/summary_${TIMESTAMP}.txt
# for gpu in 0 1 2 3; do
#     echo "GPU ${gpu} 结果:" >> ${logdir}/summary_${TIMESTAMP}.txt
#     grep -E "✅|❌" ${logdir}/gpu${gpu}_${TIMESTAMP}.log 2>/dev/null >> ${logdir}/summary_${TIMESTAMP}.txt
#     echo "" >> ${logdir}/summary_${TIMESTAMP}.txt
# done

# cat ${logdir}/summary_${TIMESTAMP}.txt
# echo "详细日志保存在: ${logdir}"








