import json
import sys
from pathlib import Path

def filter_bdd_json(input_path, output_path, keep_categories=None):
    if keep_categories is None:
        keep_categories = {"car", "person"}

    with open(input_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    frames = data.get("frames", [])
    for frame in frames:
        objects = frame.get("objects", [])
        # 只保留 category 在 keep_categories 中的标注
        filtered_objects = [
            obj for obj in objects
            if obj.get("category") in keep_categories
        ]
        frame["objects"] = filtered_objects

    # 写出新的 json
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=4)


if __name__ == "__main__":
    """
    两种用法：

    1）处理单个文件：
        python a.py <输入json路径> <输出json路径>

    2）批量处理目录下所有 json（为每个文件生成 *_car_person.json）：
        python a.py <输入目录>

       例如：
        python a.py /home/jz/gef/data/BDD100K/100k/test/
    """

    # 处理单个文件
    if len(sys.argv) == 3:
        input_json = Path(sys.argv[1])
        output_json = Path(sys.argv[2])
        filter_bdd_json(input_json, output_json)
        print(f"过滤完成，结果已保存到: {output_json}")

    # 批量处理目录
    elif len(sys.argv) == 2:
        input_dir = Path(sys.argv[1])
        if not input_dir.is_dir():
            print(f"错误：{input_dir} 不是目录")
            sys.exit(1)

        json_files = sorted(input_dir.glob("*.json"))
        if not json_files:
            print(f"目录中未找到 json 文件: {input_dir}")
            sys.exit(0)

        for json_path in json_files:
            output_path = json_path.with_name(json_path.stem + "_car_person.json")
            filter_bdd_json(json_path, output_path)
            print(f"已处理: {json_path.name} -> {output_path.name}")

        print("目录批量过滤完成。")

    else:
        print("用法：")
        print("  单文件: python a.py <输入json路径> <输出json路径>")
        print("  目录批量: python a.py <输入目录>")
        sys.exit(1)