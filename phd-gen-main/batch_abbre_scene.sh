#!/bin/bash

# 获取 scene_reconstruction 路径下的所有 scene- 开头的文件夹名
# scene_names=($(ls -d /root/autodl-tmp/HUGSIM/scene_reconstruction/scene-[0-9][0-9][0-9][0-9] 2>/dev/null | xargs -n1 basename))
scene_names=("scene-0868" "scene-0875" "scene-0882" "scene-0887" "scene-0895" "scene-0897" "scene-0910" "scene-0911")
# 遍历每个场景并执行命令
for scene_name in "${scene_names[@]}"; do
    python eval_render/export_scene.py --model_path ./scene_reconstruction/${scene_name} --output_path ./scene_reconstruction_abbreviation/${scene_name} --iteration 30000
    python eval_render/convert_scene.py --model_path /root/autodl-tmp/HUGSIM/scene_reconstruction_abbreviation/${scene_name}
done