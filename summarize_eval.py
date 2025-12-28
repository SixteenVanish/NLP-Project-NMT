import os
import json
import pandas as pd

def summarize_results(base_dir):
    summary_data = []

    # 递归遍历目录寻找 eval_results.json
    for root, dirs, files in os.walk(base_dir):
        if 'eval_results.json' in files:
            file_path = os.path.join(root, 'eval_results.json')
            
            # 获取实验名称（即当前 json 文件所在的目录名）
            experiment_name = os.path.basename(root)
            
            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    
                    # 提取关键信息
                    summary_data.append({
                        "Experiment": experiment_name,
                        "Model Type": data.get("model_type", "N/A"),
                        "Strict BLEU": data.get("strict_bleu", 0.0),
                        "Smooth BLEU": data.get("smooth_bleu", 0.0),
                        "Test Size": data.get("test_size", 0)
                    })
            except Exception as e:
                print(f"Error reading {file_path}: {e}")

    # 将结果转换为 DataFrame 以便美化输出
    if summary_data:
        df = pd.DataFrame(summary_data)
        
        # 按照模型类型和实验名排序
        df = df.sort_values(by=["Model Type", "Experiment"])
        
        print("\n" + "="*80)
        print("FINAL EVALUATION SUMMARY")
        print("="*80)
        
        # 设置显示格式
        pd.options.display.float_format = '{:.6f}'.format
        print(df.to_string(index=False))
        
        print("="*80)
        
        # 将结果保存为 CSV，方便后续制作图表或写入报告
        output_csv = "evaluation_summary.csv"
        df.to_csv(output_csv, index=False)
        print(f"Summary results saved to {output_csv}")
    else:
        print("No 'eval_results.json' files found in the specified directory.")

if __name__ == "__main__":
    # 指定你的 checkpoints 根目录
    checkpoints_root = "./checkpoints"
    summarize_results(checkpoints_root)