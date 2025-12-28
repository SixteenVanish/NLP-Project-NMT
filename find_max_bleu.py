import os
import json

def analyze_experiments(root_path):
    results = []

    # 递归遍历目录
    for root, dirs, files in os.walk(root_path):
        if 'history.json' in files:
            file_path = os.path.join(root, 'history.json')
            # 实验名取当前 history.json 所在的文件夹名称
            experiment_name = os.path.basename(root)
            
            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                
                # 获取 Strict BLEU 的最大值及其 epoch
                strict_list = data.get("valid_strict_bleus", [])
                if strict_list:
                    max_strict = max(strict_list)
                    strict_epoch = strict_list.index(max_strict) + 1
                else:
                    max_strict, strict_epoch = 0, 0

                # 获取 Smooth BLEU 的最大值及其 epoch
                smooth_list = data.get("valid_smooth_bleus", [])
                if smooth_list:
                    max_smooth = max(smooth_list)
                    smooth_epoch = smooth_list.index(max_smooth) + 1
                else:
                    max_smooth, smooth_epoch = 0, 0

                results.append({
                    "experiment": experiment_name,
                    "max_strict_bleu": max_strict,
                    "strict_epoch": strict_epoch,
                    "max_smooth_bleu": max_smooth,
                    "smooth_epoch": smooth_epoch
                })

            except Exception as e:
                print(f"Error processing {file_path}: {e}")

    # 按实验名称排序并打印结果
    print(f"{'Experiment Name':<30} | {'Strict BLEU':<12} | {'Epoch':<5} | {'Smooth BLEU':<12} | {'Epoch':<5}")
    print("-" * 80)
    for res in sorted(results, key=lambda x: x['experiment']):
        print(f"{res['experiment']:<30} | {res['max_strict_bleu']:.6f}     | {res['strict_epoch']:<5} | {res['max_smooth_bleu']:.6f}     | {res['smooth_epoch']:<5}")

if __name__ == "__main__":
    # 请将此路径替换为你真实的 checkpoints 文件夹路径
    target_dir = "./checkpoints" 
    analyze_experiments(target_dir)