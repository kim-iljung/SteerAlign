"""Topology and padding metadata shared by passes over one pair of batches.

Only bond topology is computed on the CPU. Coordinate-dependent radius graphs
stay in the model and are rebuilt at both stages exactly as before. Contexts
live for one loss/sampling call, so a later batch cannot reuse stale topology.
"""
import torch

from utils.chem import BOND_TYPES


@torch.no_grad()
def prepare_graph_context(query, reference, repulsion_hops=3):
    if query.num_graphs != reference.num_graphs:
        raise ValueError("query_batch and reference_batch must have the same number of graphs")
    device = query.pos.device
    qptr = query.ptr.detach().cpu()
    rptr = reference.ptr.detach().cpu()
    qc, rc = qptr.diff(), rptr.diff()
    B = query.num_graphs
    nq, nr = query.num_nodes, reference.num_nodes
    counts = torch.cat((qc, rc))
    starts = torch.cat((qptr[:-1], rptr[:-1] + nq))
    max_nodes = int(counts.max()) if counts.numel() else 0
    graph = torch.repeat_interleave(torch.arange(2 * B), counts)
    local = torch.arange(nq + nr) - starts[graph]
    edges = torch.cat((query.edge_index.detach().cpu(),
                       reference.edge_index.detach().cpu() + nq), dim=1)
    types = torch.cat((query.edge_type.detach().cpu(), reference.edge_type.detach().cpu()))
    shape = (2 * B, max_nodes, max_nodes)
    adj = torch.zeros(shape, dtype=torch.float32)
    type_mat = torch.zeros(shape, dtype=torch.long)
    row, col = edges
    if edges.numel():
        if not torch.equal(graph[row], graph[col]):
            raise ValueError("Bond edges must stay within each graph")
        indices = (graph[row], local[row], local[col])
        adj.index_put_(indices, torch.ones_like(row, dtype=adj.dtype), accumulate=True)
        type_mat.index_put_(indices, types.long(), accumulate=True)

    eye = torch.eye(max_nodes).expand(2 * B, -1, -1)
    first = (adj + eye > 0).float()
    reached = eye
    order_mat = torch.zeros_like(adj)
    power = first
    for hop in range(1, 4):
        if hop > 1:
            power = (torch.bmm(power, first) > 0).float()
        order_mat += (power - reached) * hop
        reached = power
    higher = torch.where(order_mat > 1, len(BOND_TYPES) + order_mat - 1, 0).long()
    new_types = type_mat + higher
    gi, li, lj = new_types.nonzero(as_tuple=True)
    topo_edges = torch.stack((starts[gi] + li, starts[gi] + lj))
    topo_types = new_types[gi, li, lj]

    max_q = int(qc.max()) if B else 0
    max_r = int(rc.max()) if B else 0
    qbatch = graph[:nq]
    rbatch = graph[nq:] - B
    qslot = qbatch * max_q + local[:nq]
    rslot = rbatch * max_r + local[nq:]
    layout = dict(B=B, nq=nq, nr=nr, max_q=max_q, max_r=max_r,
                  qslot=qslot.to(device), rslot=rslot.to(device),
                  mask_q=(torch.arange(max_q)[None] < qc[:, None]).to(device),
                  mask_r=(torch.arange(max_r)[None] < rc[:, None]).to(device))

    # Match _exclude_mask_hops, including its removal of diagonal entries in A2.
    qa = adj[:B] > 0
    qa = qa | qa.transpose(1, 2)
    excluded = qa.clone()
    if repulsion_hops >= 2:
        a2 = torch.bmm(qa.float(), qa.float()) > 0
        a2.diagonal(dim1=1, dim2=2).zero_()
        excluded |= a2
    if repulsion_hops >= 3:
        a3 = torch.bmm(a2.float(), qa.float()) > 0
        a3.diagonal(dim1=1, dim2=2).zero_()
        excluded |= a3
    valid = torch.arange(max_nodes)[None] < qc[:, None]
    pairs = (torch.ones((max_nodes, max_nodes), dtype=torch.bool).triu(1)[None]
             & ~excluded & valid[:, :, None] & valid[:, None, :])
    pg, pi, pj = pairs.nonzero(as_tuple=True)
    pair_counts = torch.bincount(pg, minlength=B).tolist()
    pair_indices = torch.stack((qptr[pg] + pi, qptr[pg] + pj)).to(device)
    return dict(topology=(topo_edges.to(device), topo_types.to(device)),
                layout=layout, repulsion_pairs=pair_indices,
                repulsion_counts=pair_counts)
