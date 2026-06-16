from huggingface_hub import hf_hub_download
import pandas as pd

# download both files
algo_path = hf_hub_download(repo_id="Kevin355/Who_and_When", filename="Algorithm-Generated.parquet", repo_type="dataset")
hand_path = hf_hub_download(repo_id="Kevin355/Who_and_When", filename="Hand-Crafted.parquet", repo_type="dataset")

# load them
algo_df = pd.read_parquet(algo_path)
hand_df = pd.read_parquet(hand_path)

print("Algorithm-Generated:", algo_df.shape)
print("Hand-Crafted:", hand_df.shape)
print()
print("Columns:", algo_df.columns.tolist())
# look at the first trace
trace = algo_df.iloc[0]

print("QUESTION:")
print(trace['question'])
print()
print("CULPRIT AGENT:", trace['mistake_agent'])
print("CULPRIT STEP:", trace['mistake_step'])
print()
print("WHY:")
print(trace['mistake_reason'])
print()
print("TOTAL STEPS IN CONVERSATION:", len(trace['history']))
print()
print("FIRST 2 STEPS:")
for i, step in enumerate(trace['history'][:2]):
    print(f"--- Step {i} ---")
    print(f"Role: {step['role']}")
    print(f"Content: {step['content'][:300]}")
    print()
    print("--- THE CULPRIT STEP (step 1) ---")
culprit = trace['history'][1]
print(f"Role: {culprit['role']}")
print(f"Content: {culprit['content']}")
from parser import build_graph

trace = algo_df.iloc[0]
G = build_graph(trace['history'])

print("GRAPH:")
print(f"Nodes: {G.number_of_nodes()}")
print(f"Edges: {G.number_of_edges()}")
print(f"Node 1 data: {G.nodes[1]}")