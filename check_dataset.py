import os


def check_iwslt_dataset(data_dir):
    print(f"检查IWSLT数据集: {data_dir}")

    if not os.path.exists(data_dir):
        print(f" 数据集目录不存在: {data_dir}")
        return False

    files = os.listdir(data_dir)
    print(f"找到 {len(files)} 个文件:")
    for file in files[:20]:  # 只显示前20个文件
        print(f"  - {file}")

    # 检查关键文件
    key_files = ['train.tags.de-en.en', 'train.tags.de-en.de']
    found_files = []

    for key_file in key_files:
        file_path = os.path.join(data_dir, key_file)
        if os.path.exists(file_path):
            found_files.append(key_file)
            # 显示文件信息
            with open(file_path, 'r', encoding='utf-8') as f:
                lines = f.readlines()
            print(f" {key_file}: {len(lines)} 行")
            # 显示前5行
            for i, line in enumerate(lines[:5]):
                print(f"    行 {i + 1}: {line.strip()}")
        else:
            print(f" 未找到: {key_file}")

    if len(found_files) == 2:
        print(" 数据集完整!")
        return True
    else:
        print(" 数据集不完整!")
        return False


if __name__ == '__main__':
    check_iwslt_dataset('/root/iwslt2017')