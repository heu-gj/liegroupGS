#!/usr/bin/env python3
# -*- coding: utf-8 -*-

def read_position_data(filename):
    """
    读取txt文件中的位置数据
    每行格式: x y theta
    """
    x_list = []
    y_list = []
    theta_list = []
    
    try:
        with open(filename, 'r', encoding='utf-8') as f:
            for line in f:
                # 去除空白字符并分割数据
                line = line.strip()
                if line:  # 跳过空行
                    data = line.split()
                    if len(data) == 3:
                        x_list.append(float(data[0]))
                        y_list.append(float(data[1]))
                        theta_list.append(float(data[2]))
    except FileNotFoundError:
        print(f"错误: 找不到文件 '{filename}'")
        return None, None, None
    except ValueError as e:
        print(f"错误: 数据格式不正确 - {e}")
        return None, None, None
    
    return x_list, y_list, theta_list


def calculate_and_print_stats(x_list, y_list, theta_list):
    """
    计算并打印每种数据的最大值和最小值,并返回最小值
    """
    if not x_list or not y_list or not theta_list:
        print("错误: 数据列表为空")
        return None
    
    # 计算最大值和最小值
    x_max = max(x_list)
    x_min = min(x_list)
    y_max = max(y_list)
    y_min = min(y_list)
    theta_max = max(theta_list)
    theta_min = min(theta_list)
    
    print("=" * 50)
    print("数据统计结果")
    print("=" * 50)
    
    print(f"\nX 坐标:")
    print(f"  最大值: {x_max:.6f}")
    print(f"  最小值: {x_min:.6f}")
    
    print(f"\nY 坐标:")
    print(f"  最大值: {y_max:.6f}")
    print(f"  最小值: {y_min:.6f}")
    
    print(f"\nTheta 角度:")
    print(f"  最大值: {theta_max:.6f}")
    print(f"  最小值: {theta_min:.6f}")
    
    print(f"\n总数据点数: {len(x_list)}")
    print("=" * 50)
    
    # 返回最小值用于归一化
    return x_min, y_min


def save_normalized_data(x_list, y_list, theta_list, x_min, y_min, output_filename):
    """
    将x和y减去最小值后保存到新文件
    """
    import os
    
    try:
        print(f"\n准备保存归一化数据...")
        print(f"  输出文件: {output_filename}")
        print(f"  绝对路径: {os.path.abspath(output_filename)}")
        
        with open(output_filename, 'w', encoding='utf-8') as f:
            for i in range(len(x_list)):
                x_normalized = x_list[i] - x_min
                y_normalized = y_list[i] - y_min
                f.write(f"{x_normalized} {y_normalized} {theta_list[i]}\n")
        
        # 验证文件是否创建成功
        if os.path.exists(output_filename):
            file_size = os.path.getsize(output_filename)
            print(f"\n✓ 归一化数据已成功保存!")
            print(f"  文件大小: {file_size} 字节")
            print(f"  X数据已减去最小值: {x_min:.6f}")
            print(f"  Y数据已减去最小值: {y_min:.6f}")
            print(f"  Theta保持不变")
        else:
            print(f"\n✗ 文件创建失败")
        
    except PermissionError:
        print(f"\n✗ 权限错误: 无法写入文件 {output_filename}")
        print("  请检查目录写入权限")
    except Exception as e:
        print(f"\n✗ 保存文件时出错: {e}")


def main():
    # 修改为你的文件名
    filename = "D:\Desktop\Graduation_project\code\data\output128x128\output\pose.txt"
    
    print(f"正在读取文件: {filename}")
    
    # 读取数据
    x_list, y_list, theta_list = read_position_data(filename)
    
    # 如果读取成功，计算并打印统计信息
    x_min=0.0
    y_min=0.0
    if x_list is not None:
        x_min,y_min=calculate_and_print_stats(x_list, y_list, theta_list)
    
    save_normalized_data(x_list, y_list, theta_list, x_min, y_min, "D:\Desktop\Graduation_project\code\data\output128x128\output\pose_test.txt")

if __name__ == "__main__":
    main()