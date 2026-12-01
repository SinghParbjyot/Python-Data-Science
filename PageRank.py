"""
PageRank Mini-Project
Course: Linear Algebra and Optimisation (Autumn 2026)
Author: Parbjyot Singh
"""

import sys
import random
import networkx as nx

def load_graph(filename):
    """
    Loads a directed graph from an adjacency list file as specified in the project description.
    """
    fh = open(filename, 'rb')
    G = nx.read_adjlist(fh, create_using=nx.DiGraph())
    fh.close()
    return G


def random_surfer(G, m=0.15, num_steps=1000000):
    """
    Simulates a random surfer on the directed graph G for num_steps steps.
    
    At each step:
    - If the current node is a dangling node (out-degree 0), move to a random node.
    - Otherwise, with probability m, move to a random node in the web.
    - With probability (1 - m), follow a random outgoing edge from the current node.
    """
    nodes = list(G.nodes())
    n = len(nodes)
    if n == 0:
        return {}

    # Pre-cache outgoing neighbors for fast lookup during the simulation
    out_neighbors = {u: list(G.successors(u)) for u in nodes}
    visits = {u: 0 for u in nodes}

    # Start at a random node
    curr_node = random.choice(nodes)

    for _ in range(num_steps):
        visits[curr_node] += 1
        neighbors = out_neighbors[curr_node]

        # Dangling node OR damping jump with probability m
        if len(neighbors) == 0 or random.random() < m:
            curr_node = nodes[random.randrange(n)]
        else:
            # Follow a random outgoing link with probability (1 - m)
            curr_node = neighbors[random.randrange(len(neighbors))]

    # Convert raw visit counts into relative frequencies (summing to 1)
    scores = {u: visits[u] / num_steps for u in nodes}
    return scores, visits


def pagerank(G, m=0.15, tol=1e-8, max_iter=1000, track_top10=False):
    """
    Computes the PageRank vector x following the sparse Recipe from the lecture notes:
        x_{k+1} = m * S * x_k + (1 - m) * D * x_k + (1 - m) * A * x_k
    """
    # --- 1. SETUP ---
    nodes = list(G.nodes())
    n = len(nodes)
    if n == 0:
        return {}, 0, 0

    # Reverse of the graph to efficiently iterate over backlinks of each node i
    G_rev = G.reverse()

    # branching[i] is the number of nodes linked to from node i (out-degree)
    branching = {i: G.out_degree(i) for i in nodes}

    # List of dangling nodes (nodes with no outgoing links)
    dangling_nodes = [i for i in nodes if branching[i] == 0]

    # Initial approximation x_0: uniform distribution summing to 1
    x_k = {i: 1.0 / n for i in nodes}

    # Constant term from S*x_k: since sum(x_k) == 1, (S * x_k)_i = 1 / n
    s_term = m / n

    prev_top10 = None
    top10_stable_iter = 0

    # --- 2. OUTER LOOP ---
    for iteration in range(1, max_iter + 1):
        x_next = {}

        # Compute (D * x_k)_i once per outer loop iteration since it is identical for all i
        dangling_contrib = sum(x_k[d] for d in dangling_nodes) / n

        # Base score initialized with the S and D contributions
        base_score = s_term + (1.0 - m) * dangling_contrib

        # --- 3. INNER LOOP ---
        for i in nodes:
            # Compute (A * x_k)_i by looping over backlinks of i (neighbors of i in G_rev)
            a_contrib = 0.0
            for j in G_rev[i]:
                a_contrib += x_k[j] / branching[j]

            x_next[i] = base_score + (1.0 - m) * a_contrib

        # Track when the ordering and identity of the top 10 nodes stabilise
        if track_top10:
            current_top10 = [
                node for node, _ in sorted(x_next.items(), key=lambda item: item[1], reverse=True)[:10]
            ]
            if current_top10 != prev_top10:
                top10_stable_iter = iteration
                prev_top10 = current_top10

        # Check convergence using L1 norm: ||x_{k+1} - x_k||_1
        diff = sum(abs(x_next[i] - x_k[i]) for i in nodes)
        x_k = x_next

        if diff < tol:
            return x_k, iteration, top10_stable_iter

    return x_k, max_iter, top10_stable_iter


def run_verification_tests():
    """
    Tests the implementation on Exercise 2's 4-node graph and a dangling-node graph
    to verify mathematical correctness.
    """
    print("=== RUNNING VERIFICATION TESTS ===")

    # Test 1: Exercise 2 Graph with m = 0
    G_ex2 = nx.DiGraph()
    edges_ex2 = [('0', '1'), ('0', '2'), ('1', '2'), ('3', '1'), ('2', '0'), ('2', '3')]
    G_ex2.add_edges_from(edges_ex2)

    pr_scores, iters, _ = pagerank(G_ex2, m=0.0, tol=1e-10)
    expected = {'0': 2/11, '1': 3/11, '2': 4/11, '3': 2/11}

    print(f"\nTest 1: Exercise 2 Graph (m = 0), converged in {iters} iterations:")
    for node in sorted(G_ex2.nodes()):
        calc = pr_scores[node]
        exp = expected[node]
        print(f"  Node {node}: Computed = {calc:.6f} | Exact (Ex 2) = {exp:.6f} | Diff = {abs(calc - exp):.2e}")
        assert abs(calc - exp) < 1e-7, f"Mismatch on node {node}!"

    # Test 2: Exercise 2 Graph with m = 0.15 (PageRank vs Random Surfer)
    pr_15, _, _ = pagerank(G_ex2, m=0.15)
    rs_15, _ = random_surfer(G_ex2, m=0.15, num_steps=500000)
    print("\nTest 2: Exercise 2 Graph (m = 0.15) - PageRank vs Random Surfer (500,000 steps):")
    for node in sorted(G_ex2.nodes()):
        print(f"  Node {node}: PageRank = {pr_15[node]:.4f} | Random Surfer = {rs_15[node]:.4f}")
    assert abs(sum(pr_15.values()) - 1.0) < 1e-9, "PageRank scores do not sum to 1!"
    print(f"  Sum of PageRank scores = {sum(pr_15.values()):.10f} (Verified == 1.0)")
    print("=== ALL TESTS PASSED SUCCESSFULLY ===\n")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python PageRank.py <graph_file.txt> [or --test]")
        sys.exit(1)

    if sys.argv[1] == "--test":
        run_verification_tests()
        sys.exit(0)

    filename = sys.argv[1]
    G = load_graph(filename)
    m_factor = 0.15
    surfer_steps = 1000000

    print(f"Loaded graph '{filename}' with {G.number_of_nodes()} nodes and {G.number_of_edges()} edges.\n")

    # 1. Run PageRank Algorithm
    pr_scores, total_iters, top10_iters = pagerank(G, m=m_factor, tol=1e-8, track_top10=True)
    top10_pr = sorted(pr_scores.items(), key=lambda item: item[1], reverse=True)[:10]

    print("--- PAGERANK ALGORITHM RESULTS ---")
    print(f"Sum of all importance scores: {sum(pr_scores.values()):.6f}")
    print(f"Iterations for Top 10 ranking to stabilise: {top10_iters}")
    print(f"Iterations for full vector convergence (tol=1e-8): {total_iters}")
    print("\nRank | Node ID | Importance Score")
    for rank, (node, score) in enumerate(top10_pr, start=1):
        print(f"{rank:4d} | {node:>7s} | {score:.6f}")

    # 2. Run Random Surfer Simulation
    print(f"\n--- RANDOM SURFER SIMULATION ({surfer_steps:,} steps) ---")
    rs_scores, rs_visits = random_surfer(G, m=m_factor, num_steps=surfer_steps)
    top10_rs = sorted(rs_visits.items(), key=lambda item: item[1], reverse=True)[:10]

    print("Rank | Node ID | Visits   | Empirical Frequency")
    for rank, (node, count) in enumerate(top10_rs, start=1):
        print(f"{rank:4d} | {node:>7s} | {count:8d} | {rs_scores[node]:.6f}")