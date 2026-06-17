from huggingface_hub import hf_hub_download
import pandas as pd
from judge import judge_all_at_once

algo_path = hf_hub_download(repo_id="Kevin355/Who_and_When", filename="Algorithm-Generated.parquet", repo_type="dataset")
algo_df = pd.read_parquet(algo_path)

trace = algo_df.iloc[0]

predicted_step = judge_all_at_once(trace)

print(f"Predicted type: {type(predicted_step)}, value: {predicted_step!r}")
print(f"Actual type: {type(trace['mistake_step'])}, value: {trace['mistake_step']!r}")
print(f"Predicted culprit step: {predicted_step}")
print(f"Actual culprit step:    {trace['mistake_step']}")
print(f"Match: {predicted_step == int(trace['mistake_step'])}")