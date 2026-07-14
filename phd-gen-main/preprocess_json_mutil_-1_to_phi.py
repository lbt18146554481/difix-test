import json
import os

def invert_phi_values(json_file_path):
    """
    读取JSON文件，将所有phi值乘以-1，并覆盖原文件
    """
    # 检查文件是否存在
    if not os.path.exists(json_file_path):
        print(f"错误：文件 {json_file_path} 不存在")
        return False
    
    try:
        # 读取JSON文件
        with open(json_file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        # 递归遍历所有字典，找到phi字段并取反
        def process_phi(obj):
            if isinstance(obj, dict):
                # 如果当前字典有phi字段，取反
                if 'phi' in obj and isinstance(obj['phi'], (int, float)):
                    obj['phi'] = obj['phi'] * -1
                # 递归处理字典中的所有值
                for key, value in obj.items():
                    process_phi(value)
            elif isinstance(obj, list):
                # 递归处理列表中的所有元素
                for item in obj:
                    process_phi(item)
            # 其他类型（字符串、数字等）不做处理
        
        # 执行处理
        process_phi(data)
        
        # 写回原文件
        with open(json_file_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=4, ensure_ascii=False)
        
        print(f"成功处理文件：{json_file_path}")
        return True
        
    except json.JSONDecodeError as e:
        print(f"JSON解析错误：{e}")
        return False
    except Exception as e:
        print(f"处理文件时出错：{e}")
        return False

if __name__ == "__main__":
    # 指定JSON文件路径
    json_file = "/root/autodl-tmp/PHD-Gen/simulated_coordinates/scene_0107_1(15693_86477)_tracks_converted_using_for_PHD_Gen.json"
    
    # 执行处理
    success = invert_phi_values(json_file)
    
    if success:
        print("所有phi值已成功取反！")
    else:
        print("处理失败！")