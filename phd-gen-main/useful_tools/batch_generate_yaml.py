import os
import yaml

# Define paths
source_dir = "autodl-tmp/HUGSIM/scene_reconstruction_abbreviation"
output_dir = "autodl-tmp/HUGSIM/configs/benchmark/nuscenes"

# Create output directory if it doesn't exist
os.makedirs(output_dir, exist_ok=True)

# Base YAML content (without scene_name)
base_config = {
    'mode': 'medium_00',
    'plan_list': [
        [0.7, 10, -0.3, 0, 4, "car2", "ConstantPlanner", {}]
    ],
    'load_HD_map': False,
    'start_euler': [0.0, 0.0, 0],
    'start_ab': [0, 0],
    'start_velo': 1,
    'start_steer': 0,
    'scene_name': '',  # Will be filled in
    'iteration': 30000
}

# Get all subdirectory names from source directory
try:
    subdirs = [d for d in os.listdir(source_dir) 
               if os.path.isdir(os.path.join(source_dir, d))]
    
    if not subdirs:
        print(f"No subdirectories found in {source_dir}")
    else:
        # Create YAML file for each subdirectory
        for folder_name in subdirs:
            # Update scene_name
            base_config['scene_name'] = folder_name
            
            # Create output file path
            output_file = os.path.join(output_dir, f"{folder_name}.yaml")
            
            # Write YAML file
            with open(output_file, 'w', encoding='utf-8') as f:
                yaml.dump(base_config, f, default_flow_style=False, 
                         allow_unicode=True, sort_keys=False)
            
            print(f"Created: {output_file}")
        
        print(f"\nTotal {len(subdirs)} YAML files generated in {output_dir}")
        
except FileNotFoundError:
    print(f"Directory not found: {source_dir}")
except Exception as e:
    print(f"An error occurred: {e}")