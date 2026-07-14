#!/bin/bash

# Source directory containing JSON files
json_dir="/root/autodl-tmp/openapi-sdk-python/acc_steer_data/scene_for_PHD_Gen"
dataset_name="nuscenes"
method_name="ltf"
ad_cuda=0

# Loop through all JSON files in the directory
for scene_json_pth in ${json_dir}/*.json; do
    # Get the filename without path and extension
    filename=$(basename "$scene_json_pth" .json)
    
    # Extract the number from the filename (assuming format: scene_NUMBER_*)
    # This regex extracts the first number after "scene_"
    if [[ $filename =~ scene_([0-9]+) ]]; then
        number=${BASH_REMATCH[1]}
        
        # Add leading zero if number has 3 digits
        if [[ ${#number} -eq 3 ]]; then
            number="0${number}"
        fi
        
        # Create scenario_name
        scenario_name="scene-${number}"
        
        echo "Processing: $filename"
        echo "  JSON: $scene_json_pth"
        echo "  Scenario: $scenario_name"
        
        # Check if config file exists
        config_file="./configs/benchmark/${dataset_name}/${scenario_name}.yaml"
        if [ ! -f "$config_file" ]; then
            echo "  Warning: Config file not found: $config_file"
            echo "  Skipping..."
            echo "---"
            continue
        fi
        echo "${dataset_name}"
        # Run the Python script
        CUDA_VISIBLE_DEVICES=0 \
        python closed_loop.py \
          --scenario_path ./configs/benchmark/${dataset_name}/${scenario_name}.yaml \
          --base_path ./configs/sim/${dataset_name}_base.yaml \
          --camera_path ./configs/sim/${dataset_name}_camera.yaml \
          --kinematic_path ./configs/sim/kinematic.yaml \
          --ad ${method_name} \
          --ad_cuda ${ad_cuda} \
          --scene_json_pth ${scene_json_pth} \
          --save_frames
        
        echo "---"
    else
        echo "Warning: Filename '$filename' doesn't match pattern 'scene_NUMBER_*'"
        echo "Skipping..."
        echo "---"
    fi
done

echo "All files processed!"


# !/bin/bash
# scene_json_pth="/root/autodl-tmp/openapi-sdk-python/acc_steer_data/scene_for_PHD_Gen/scene_0107_1(15693_86477)_tracks_converted_using_for_PHD_Gen.json"
# dataset_name=nuscenes
# scenario_name=scene-0107-medium-00
# method_name=ltf
# ad_cuda=0

# CUDA_VISIBLE_DEVICES=0 \
# python closed_loop.py \
#   --scenario_path ./configs/benchmark/${dataset_name}/${scenario_name}.yaml \
#   --base_path ./configs/sim/${dataset_name}_base.yaml \
#   --camera_path ./configs/sim/${dataset_name}_camera.yaml \
#   --kinematic_path ./configs/sim/kinematic.yaml \
#   --ad ${method_name} \
#   --ad_cuda ${ad_cuda} \
#   --scene_json_pth ${scene_json_pth} \

