#!/usr/bin/env python3
"""
从 checkpoint 目录里提取路由器权重（fc1.weight / fc1.bias）。
支持：
 - safetensors 分片（model.safetensors.index.json + model-0000*.safetensors）
 - 单个 .safetensors 文件
 - PyTorch 单文件 state_dict (.pt/.pth/.bin)

用法：
  python3 extract_router.py --ckpt_dir /full/path/to/checkpoint_dir --out /full/path/to/router.pth
"""
import argparse
import os
import sys
import json
import torch

def try_load_safetensors(shard_path, keys_of_interest):
    try:
        from safetensors.torch import load_file
    except Exception as e:
        raise RuntimeError("请先安装 safetensors: pip install safetensors") from e
    data = load_file(shard_path)
    out = {}
    for k in list(data.keys()):
        for patt in keys_of_interest:
            if patt in k:
                out[k] = data[k].cpu()
    return out

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt_dir", required=True, help="checkpoint 目录（建议使用绝对路径）")
    parser.add_argument("--out", required=True, help="输出 router 文件路径，例如 ./router.pth")
    args = parser.parse_args()

    ckpt_dir = os.path.abspath(args.ckpt_dir)
    if not os.path.isdir(ckpt_dir):
        print(f"ERROR: ckpt_dir 不存在或不是目录: {ckpt_dir}", file=sys.stderr)
        sys.exit(1)

    # 这些关键字用于在 state_dict key 中查找路由层的 weight/bias 名称
    # 会匹配包含这些字符串并且以 weight/bias 结尾的键
    weight_patterns = ["fc1.weight", ".fc1.weight", "wg.weight", ".wg.weight", "wg_fc1.weight", "gate_proj.weight", "gate.weight"]
    bias_patterns = ["fc1.bias", ".fc1.bias", "wg.bias", ".wg.bias", "wg_fc1.bias", "gate_proj.bias", "gate.bias"]

    # 1) 检查是否存在 model.safetensors.index.json（分片索引）
    index_json = os.path.join(ckpt_dir, "model.safetensors.index.json")
    found = {}
    if os.path.exists(index_json):
        print("发现 model.safetensors.index.json（safetensors 分片），解析索引...")
        with open(index_json, "r", encoding="utf-8") as f:
            idx = json.load(f)
        # idx 结构里通常是 {"metadata":..., "weight_map": {name: file, ...}}
        weight_map = idx.get("weight_map", idx.get("model_weights", None)) or idx.get("weight_map", None) or idx
        # collect shard files that may contain candidate keys
        candidate_shards = set()
        for name, shard in weight_map.items():
            ln = name.lower()
            if any(patt in ln for patt in [p.lower() for p in weight_patterns + bias_patterns]):
                candidate_shards.add(os.path.join(ckpt_dir, shard))
        if not candidate_shards:
            # fallback: try to scan all shards (may be slower)
            candidate_shards = set(os.path.join(ckpt_dir, x) for x in set(weight_map.values()))
        print("将扫描这些 shard 文件：", candidate_shards)
        # 从这些 shards 中加载并查找候选键
        collected = {}
        for shard in candidate_shards:
            if not os.path.exists(shard):
                continue
            print("加载 shard:", shard)
            shard_data = try_load_safetensors(shard, ["fc1", "wg", "gate", "wg_fc1", "gate_proj"])
            for k, v in shard_data.items():
                collected[k] = v
        # 从 collected 中选择 weight/bias
        # 优先找精确的 fc1.weight/fc1.bias
        state = {}
        for k in collected.keys():
            lk = k.lower()
            if lk.endswith("fc1.weight"):
                state["fc1.weight"] = collected[k]
            if lk.endswith("fc1.bias"):
                state["fc1.bias"] = collected[k]
        # 否则尝试 wg.weight/wg.bias
        if "fc1.weight" not in state:
            for k in collected.keys():
                lk = k.lower()
                if "wg" in lk and lk.endswith("weight"):
                    state["fc1.weight"] = collected[k]
                if "wg" in lk and lk.endswith("bias"):
                    state["fc1.bias"] = collected[k]
        if "fc1.weight" in state:
            out_path = os.path.abspath(args.out)
            os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
            torch.save(state, out_path)
            print("已保存 router 到:", out_path)
            return
        else:
            print("在 safetensors 分片中未找到 fc1/wg 对应键，下面尝试加载完整 safetensors 或 pytorch 文件...")

    # 2) 如果存在单个 .safetensors 文件，尝试加载它
    single_safetensors = None
    for fname in os.listdir(ckpt_dir):
        if fname.endswith(".safetensors"):
            single_safetensors = os.path.join(ckpt_dir, fname)
            break
    if single_safetensors:
        print("发现单个 safetensors 文件，加载:", single_safetensors)
        try:
            from safetensors.torch import load_file
            data = load_file(single_safetensors)
            # 查找 keys
            state = {}
            for k, v in data.items():
                lk = k.lower()
                if lk.endswith("fc1.weight"):
                    state["fc1.weight"] = v.cpu()
                if lk.endswith("fc1.bias"):
                    state["fc1.bias"] = v.cpu()
            if "fc1.weight" not in state:
                # 尝试 wg 名称
                for k, v in data.items():
                    lk = k.lower()
                    if "wg" in lk and lk.endswith("weight") and "fc1.weight" not in state:
                        state["fc1.weight"] = v.cpu()
                    if "wg" in lk and lk.endswith("bias") and "fc1.bias" not in state:
                        state["fc1.bias"] = v.cpu()
            if "fc1.weight" in state:
                out_path = os.path.abspath(args.out)
                os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
                torch.save(state, out_path)
                print("已保存 router 到:", out_path)
                return
        except Exception as e:
            print("加载单个 safetensors 失败:", e)

    # 3) 最后尝试查找 pytorch 文件 (.pt .pth .bin)
    # 找到任意一个并用 torch.load 加载 (可能很大)
    for fname in os.listdir(ckpt_dir):
        if fname.endswith(".pt") or fname.endswith(".pth") or fname.endswith(".bin"):
            full = os.path.join(ckpt_dir, fname)
            print("尝试用 torch.load 加载:", full)
            try:
                sd = torch.load(full, map_location="cpu")
                # sd 可能是 state_dict 或包含 "model_state_dict"
                if "state_dict" in sd:
                    sd = sd["state_dict"]
                state = {}
                for k, v in sd.items():
                    lk = k.lower()
                    if lk.endswith("fc1.weight"):
                        state["fc1.weight"] = v.cpu()
                    if lk.endswith("fc1.bias"):
                        state["fc1.bias"] = v.cpu()
                if "fc1.weight" not in state:
                    for k, v in sd.items():
                        lk = k.lower()
                        if "wg" in lk and lk.endswith("weight") and "fc1.weight" not in state:
                            state["fc1.weight"] = v.cpu()
                        if "wg" in lk and lk.endswith("bias") and "fc1.bias" not in state:
                            state["fc1.bias"] = v.cpu()
                if "fc1.weight" in state:
                    out_path = os.path.abspath(args.out)
                    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
                    torch.save(state, out_path)
                    print("已保存 router 到:", out_path)
                    return
            except Exception as e:
                print("torch.load 失败:", e)
    print("ERROR: 未能在 checkpoint 目录中找到路由权重 (fc1 或 wg)。请检查目录下的文件名并把输出目录提供给我以便进一步排查。")
    sys.exit(1)

if __name__ == "__main__":
    main()