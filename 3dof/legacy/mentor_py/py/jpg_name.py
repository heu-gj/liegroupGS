import os
import glob

def rename_jpg_files(folder):
    # 支持 .jpg / .JPG
    pattern_list = ["*.jpg", "*.JPG"]

    for pattern in pattern_list:
        for filepath in glob.glob(os.path.join(folder, pattern)):
            folder_dir, filename = os.path.split(filepath)
            name, ext = os.path.splitext(filename)

            # 只处理形如 6 位数字 的文件名，比如 001698
            if len(name) == 6 and name.isdigit():
                new_name = str(int(name)) + ext  # 去掉前导零
                new_path = os.path.join(folder_dir, new_name)

                # 如果目标文件已存在，先删掉（确保在 Windows 上也能覆盖）
                if os.path.exists(new_path) and new_path != filepath:
                    os.remove(new_path)

                print(f"重命名: {filename} -> {new_name}")
                os.rename(filepath, new_path)

    print("全部处理完成。")


if __name__ == "__main__":
    # ✅ 把这里改成你的图片所在文件夹
    folder_path = r"D:/Desktop/Graduation_project/code/data/output128x128/output"
    rename_jpg_files(folder_path)
