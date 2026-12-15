import pickle
import random
import os


def load_pose_entries(txt_path):
    """
    读取 txt 文件
    返回:
    [
        ('1.jpg', (x, y, theta)),
        ...
    ]
    """
    entries = []

    with open(txt_path, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            line = line.strip()
            if not line:
                continue

            x_str, y_str, theta_str = line.split()

            x = float(x_str)
            y = float(y_str)
            theta = float(theta_str)

            img_name = f"{idx + 1}.jpg"
            entries.append((img_name, (x, y, theta)))

    return entries


def split_train_test(entries, test_ratio=0.05, seed=42):
    """
    划分 train / test
    """
    n = len(entries)
    if n == 0:
        return [], []

    n_test = max(1, int(n * test_ratio))
    indices = list(range(n))

    random.seed(seed)
    test_idx = set(random.sample(indices, n_test))

    train_entries = []
    test_entries = []

    for i, entry in enumerate(entries):
        if i in test_idx:
            test_entries.append(entry)
        else:
            train_entries.append(entry)

    return train_entries, test_entries


def deduplicate_by_pose(entries):
    """
    按 (x, y, theta) 去重，重复时只保留第一个
    返回:
    - unique_entries
    - duplicate_count
    """
    seen_poses = set()
    unique_entries = []
    duplicate_count = 0

    for img_name, (x, y, theta) in entries:
        pose_key = (x, y, theta)

        if pose_key in seen_poses:
            duplicate_count += 1
            continue

        seen_poses.add(pose_key)
        unique_entries.append((img_name, (x, y, theta)))

    return unique_entries, duplicate_count


def deduplicate_by_interval(entries, xy_interval=0.01, theta_interval=1):
    """
    按区间去重，重复区间只保留第一个
    返回:
    - unique_entries
    - duplicate_count
    """
    seen_intervals = set()
    unique_entries = []
    duplicate_count = 0

    for img_name, (x, y, theta) in entries:
        kx = int(x / xy_interval)
        ky = int(y / xy_interval)
        kt = int(theta / theta_interval)

        interval_key = (kx, ky, kt)

        if interval_key in seen_intervals:
            duplicate_count += 1
            continue

        seen_intervals.add(interval_key)
        unique_entries.append((img_name, (x, y, theta)))

    return unique_entries, duplicate_count


def group_by_interval(entries, xy_interval=0.01, theta_interval=1):
    """
    按区间组织成与原代码兼容的 dict:
    {
        (kx, ky, kt): ('1.jpg', (x, y, theta))
    }
    """
    grouped_dict = {}

    for img_name, (x, y, theta) in entries:
        kx = int(x / xy_interval)
        ky = int(y / xy_interval)
        kt = int(theta / theta_interval)

        key = (kx, ky, kt)
        value = (img_name, (x, y, theta))

        grouped_dict[key] = value

    return grouped_dict


def print_pose_range(entries, name):
    """
    打印 x / y / theta 最小值和最大值
    """
    if not entries:
        print(f"\n{name} 数据为空")
        return

    xs = []
    ys = []
    thetas = []

    for _, (x, y, theta) in entries:
        xs.append(x)
        ys.append(y)
        thetas.append(theta)

    print(f"\n{name} 数据范围统计")
    print(f"x 最小值: {min(xs)}")
    print(f"x 最大值: {max(xs)}")
    print(f"y 最小值: {min(ys)}")
    print(f"y 最大值: {max(ys)}")
    print(f"theta 最小值: {min(thetas)}")
    print(f"theta 最大值: {max(thetas)}")


def save_json(obj, path):
    """
    保存 JSON 文件
    """
    dir_name = os.path.dirname(path)
    if dir_name:
        os.makedirs(dir_name, exist_ok=True)

    with open(path, "wb") as f:
        pickle.dump(obj, f)

    print(f"已保存: {path}")


if __name__ == "__main__":
    base_dir = "D:\Desktop\Graduation_project\code\data\output128x128\output"
    pose_txt_path = os.path.join(base_dir, "pose_test.txt")
    train_json_path = os.path.join(base_dir, "train_meta.json")
    test_json_path = os.path.join(base_dir, "test_meta.json")

    test_ratio = 0.15
    seed = 42
    xy_interval = 0.01
    theta_interval = 0.5

    # 1. 读取全部数据
    entries = load_pose_entries(pose_txt_path)
    print(f"原始总样本数: {len(entries)}")
    print_pose_range(entries, "全部数据")

    # 2. 划分 train / test
    train_entries, test_entries = split_train_test(entries, test_ratio=test_ratio, seed=seed)
    print(f"\ntrain 原始样本数: {len(train_entries)}")
    print(f"test 原始样本数: {len(test_entries)}")

    print_pose_range(train_entries, "train")
    print_pose_range(test_entries, "test")

    # 3. 先按 pose 去重
    train_pose_unique, train_pose_dup = deduplicate_by_pose(train_entries)
    test_pose_unique, test_pose_dup = deduplicate_by_pose(test_entries)

    print("\n按 (x, y, theta) 去重统计")
    print(f"train pose 重复丢弃数: {train_pose_dup}")
    print(f"test pose 重复丢弃数: {test_pose_dup}")
    print(f"train pose 去重后样本数: {len(train_pose_unique)}")
    print(f"test pose 去重后样本数: {len(test_pose_unique)}")

    # 4. 再按区间去重
    train_interval_unique, train_interval_dup = deduplicate_by_interval(
        train_pose_unique,
        xy_interval=xy_interval,
        theta_interval=theta_interval
    )
    test_interval_unique, test_interval_dup = deduplicate_by_interval(
        test_pose_unique,
        xy_interval=xy_interval,
        theta_interval=theta_interval
    )

    print("\n按区间去重统计")
    print(f"train 区间重复丢弃数: {train_interval_dup}")
    print(f"test 区间重复丢弃数: {test_interval_dup}")
    print(f"train 区间去重后样本数: {len(train_interval_unique)}")
    print(f"test 区间去重后样本数: {len(test_interval_unique)}")

    # 5. 再按区间组织成 dict
    train_dict = group_by_interval(
        train_interval_unique,
        xy_interval=xy_interval,
        theta_interval=theta_interval
    )
    test_dict = group_by_interval(
        test_interval_unique,
        xy_interval=xy_interval,
        theta_interval=theta_interval
    )

    print("\n最终区间划分统计")
    print(f"train 区间数量: {len(train_dict)}")
    print(f"test 区间数量: {len(test_dict)}")
    print(f"最终总样本数: {len(train_dict) + len(test_dict)}")

    # 6. 保存 JSON
    save_json(train_dict, train_json_path)
    save_json(test_dict, test_json_path)
