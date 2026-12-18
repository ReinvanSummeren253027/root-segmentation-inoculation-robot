"""Step 4 of 4: the primary root of one plant, its length and its tip.

Root system architecture, reduced to the two numbers the rest of the system needs.
Skeletonise the plant's mask, turn the skeleton into a graph whose nodes are its
junctions and endpoints and whose edges are its branches weighted by curve length, then
take the shortest path from the topmost node to the lowest. That path is the primary
root: its weight is the root length, and its last node is the root tip the pipette is
aimed at.

One instance can be several disconnected pieces, so the piece spanning the most rows is
measured and the rest are discarded. A version that continues the path across the gaps
instead was written and measured, and changed nothing: the unmeasured pieces are 17-236
px tall against roots of 300-1450 px, and 8 of 23 lie beside the main piece rather than
above or below it, so any gap cap loose enough to join a real break also joins debris
2000 px away. Kept here as a measured negative result rather than as code.
"""

import networkx as nx
import numpy as np
from skan import Skeleton, summarize
from skimage.morphology import skeletonize

def skeleton_of(mask):
    """One plant's mask -> its one-pixel-wide skeleton, as a boolean array."""
    return skeletonize(mask > 0)


def branch_table(skeleton):
    """Skeleton -> one row per branch: the two nodes it joins and its curve length."""
    return summarize(Skeleton(skeleton), separator="_")


def to_graph(table):
    """Branch table -> (graph, rows, cols).

    The graph's nodes are the skeleton's junctions and endpoints, its edges are the
    branches, weighted by `branch_distance`. `rows` and `cols` give each node its
    position in the image, so the top and the bottom of the plant can be found.
    """
    graph = nx.Graph()
    rows, cols = {}, {}
    for branch in table.itertuples():
        src, dst = int(branch.node_id_src), int(branch.node_id_dst)
        rows[src], cols[src] = int(branch.image_coord_src_0), int(branch.image_coord_src_1)
        rows[dst], cols[dst] = int(branch.image_coord_dst_0), int(branch.image_coord_dst_1)
        distance = float(branch.branch_distance)
        # Two nodes can be joined by more than one branch; keep the shorter one, so the
        # path length never counts a detour it did not take.
        if not graph.has_edge(src, dst) or distance < graph[src][dst]["weight"]:
            graph.add_edge(src, dst, weight=distance)
    return graph, rows, cols


def main_part(graph, rows):
    """The connected part of the graph spanning the most rows, and how many parts there are.

    One instance can be several disconnected pieces (see the module docstring), and the primary
    root is the piece that reaches furthest down the plate.
    """
    parts = list(nx.connected_components(graph))
    span = lambda part: max(rows[n] for n in part) - min(rows[n] for n in part)
    return max(parts, key=span), len(parts)


def primary_path(graph, nodes, rows):
    """Shortest path from the topmost to the lowest node of `nodes`, by branch distance.

    Returns (path, drop, length): the nodes it visits, how far down the plate it reaches,
    and the length of the curve along the skeleton.
    """
    top = min(nodes, key=lambda node: rows[node])
    bottom = max(nodes, key=lambda node: rows[node])
    if top == bottom:
        return [top], 0.0, 0.0
    sub = graph.subgraph(nodes)
    path = nx.dijkstra_path(sub, top, bottom, weight="weight")
    length = nx.dijkstra_path_length(sub, top, bottom, weight="weight")
    return path, float(rows[bottom] - rows[top]), float(length)


def lowest_pixel(mask):
    """The lowest mask pixel as (x, y). The fallback tip when there is no usable skeleton."""
    ys, xs = np.nonzero(mask > 0)
    i = int(np.argmax(ys))
    return int(xs[i]), int(ys[i])


def primary_root(mask):
    """One plant's mask -> its primary root measurements.

    Returns a dict:
        length       the primary root length in pixels of the original image
        tip_x, tip_y the root tip in original image pixels, where the robot aims
        drop         how far down the plate the root reaches, in pixels
        verticality  drop / length, 1.0 for a straight vertical root, 0.0 if length is 0
        parts        how many disconnected pieces this instance's skeleton had
    """
    empty = {"length": 0.0, "tip_x": 0, "tip_y": 0, "drop": 0.0, "verticality": 0.0, "parts": 0}
    if not (mask > 0).any():
        return empty

    skeleton = skeleton_of(mask)
    if skeleton.sum() < 2:                    # a speck: no curve to measure
        x, y = lowest_pixel(mask)
        return {**empty, "tip_x": x, "tip_y": y, "parts": 1}

    table = branch_table(skeleton)
    if not len(table):
        x, y = lowest_pixel(mask)
        return {**empty, "tip_x": x, "tip_y": y, "parts": 1}

    graph, rows, cols = to_graph(table)
    nodes, parts = main_part(graph, rows)
    path, drop, length = primary_path(graph, nodes, rows)
    tip = path[-1]
    return {"length": length, "tip_x": cols[tip], "tip_y": rows[tip], "drop": drop,
            "verticality": float(drop / length) if length else 0.0, "parts": parts}


def measure(masks):
    """One plant mask per plant, left to right -> one measurement dict per plant."""
    return [primary_root(mask) for mask in masks]
