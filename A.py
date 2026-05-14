import sys
from collections import defaultdict

def solve():
    input_data = sys.stdin.buffer.read().split()
    idx = 0
    n, s, t = int(input_data[0]), int(input_data[1]), int(input_data[2])
    idx = 3
    adj = defaultdict(list)
    for _ in range(n - 1):
        a, b, w = int(input_data[idx]), int(input_data[idx+1]), int(input_data[idx+2])
        idx += 3
        adj[a].append((b, w))
        adj[b].append((a, w))

    # BFS/DFS from s to t
    stack = [(s, 0)]
    visited = [False] * (n + 1)
    visited[s] = True
    while stack:
        node, dist = stack.pop()
        if node == t:
            print(dist)
            return
        for nxt, w in adj[node]:
            if not visited[nxt]:
                visited[nxt] = True
                stack.append((nxt, dist + w))

solve()