import networkx as nx
import random
import sys

#M = 0.15
#Contributors Parbjyot Singh , Armin Ujvari and Lucian Stoica
def GraphLoader(filename):
    file = open(filename, 'rb')
    G = nx.read_adjlist(file, create_using=nx.DiGraph())
    file.close()

    return G

def RandomSurfer(G, steps, m):
    nodes = list(G.nodes())
    map = {}
    for v in G.nodes():
        map[v] = list(G.successors(v))

    visits = {}
    for v in G.nodes():
        visits[v] = 0

    current = random.choice(nodes)
    prob = 1 - m
    
    for i in range(steps):    
        visits[current] += 1
        rng = random.random()
        if len(map[current]) == 0:
            current = random.choice(nodes)
        elif rng <= prob:
            current = random.choice(map[current])
        else:
            current = random.choice(nodes)


    sortedVisits = sorted(visits.items(), key=lambda item: item[1], reverse=True)


    print("\n========================================================= \nRandom Surfer Top 10 Most visited(node + visits): \n========================================================= \n")

    k = 0
    while k < 10 and k < len(sortedVisits):
        node = sortedVisits[k][0]
        count = sortedVisits[k][1]
        print(node, count)
        k += 1

def PageRank(G, m):
    n = G.number_of_nodes()
    R = G.reverse()

    branching = {}
    danglingNodes = []
    for v in G.nodes():
        if G.out_degree(v) == 0:
            danglingNodes.append(v)
        
        branching[v] = G.out_degree(v)

    x = {}
    for v in G.nodes():
        x[v] = 1 / n

    pot = m / n

    change = 1
    passes = 0
    while change > 1e-10:
        xNew = {}
        danglingScore = 0
        
        for j in danglingNodes:
            danglingScore += x[j]
        
        danglingScore = danglingScore / n
        
        for i in R.nodes():
            scoreFromLinks = 0
            for j in R.successors(i):
                scoreFromLinks += x[j] / branching[j]

            xNew[i] = (1 - m) * (scoreFromLinks + danglingScore) + pot

        #This change variable was the work of AI, it is the condition for the while loop and when the changes in scores get small enough the loop stops
        change = 0
        for v in x:
            change += abs(xNew[v] - x[v])
        
        x = xNew  
        passes += 1

    sortedX = sorted(x.items(), key=lambda item: item[1], reverse=True)

    rank = 0
    print("\n========================================================= \nPageRank method: \n=========================================================\n")
    while rank < 10 and rank < len(sortedX):
        print(f"Rank: {rank + 1}, Node: {sortedX[rank][0]}, Score: {sortedX[rank][1]}")
        rank += 1


    print(f"Total scores across the nodes: {sum(x.values())}")
    print(f"Total number of passes: {passes}")

def main():
    G = GraphLoader(sys.argv[1])
    RandomSurfer(G, 1000, 0.15)
    PageRank(G, 0.15)

main()

