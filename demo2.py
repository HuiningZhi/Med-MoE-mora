import subprocess
import os


print(1)

print(2)

# 定义.sh脚本文件的路径
sh_script_path = "/mnt/nvme1/Processed/Med-MoE-main/scripts/train_scripts/phi2/pretrain.sh"

# 检查.sh文件是否存在
if os.path.exists(sh_script_path):
    try:
        # 使用subprocess执行.sh脚本
        result = subprocess.run(["bash", sh_script_path], check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

        # 输出脚本的标准输出和标准错误
        print("标准输出：")
        print(result.stdout.decode())

        print("标准错误：")
        print(result.stderr.decode())

    except subprocess.CalledProcessError as e:
        print(f"脚本执行失败: {e}")
else:
    print(f"脚本文件 {sh_script_path} 不存在。")
