import networkx as nx

def build_graph(history):
    G = nx.DiGraph()  # directed graph

    # add each step as a node
    for i, step in enumerate(history):
        G.add_node(i, 
            role=step['role'],
            content=step['content'],
            step_index=i
        )

    # add sequential edges (step 0 → 1 → 2 etc)
    for i in range(len(history) - 1):
        G.add_edge(i, i + 1)

    return G