"""Packed GPU-resident molecular pairs and immutable graph metadata.

Coordinates, atom/bond tensors, 3-hop topology, and repulsion-pair indices are
stored as a few flat tensors. Batch construction gathers them on the GPU;
coordinate-dependent radius neighborhoods remain the model's responsibility.
"""
import math
import time

import torch
from torch.utils.data import RandomSampler
from torch_geometric.data import Batch, Data

from models.graph_context import prepare_graph_context


def _offsets(counts):
    return torch.cat((torch.zeros(1, dtype=torch.long), counts.cumsum(0)))


def _cat(parts, width=None, dtype=torch.long):
    if parts:
        return torch.cat(parts, dim=1 if width is not None else 0).contiguous()
    return torch.empty((width, 0) if width is not None else (0,), dtype=dtype)


def _graph_record(record, reference=False):
    suffix = '_r' if reference else ''
    return Data(atom_type=getattr(record, 'atom_type' + suffix),
                pos=getattr(record, 'pos' + suffix),
                edge_index=getattr(record, 'edge_index' + suffix),
                edge_type=getattr(record, 'edge_type' + suffix))


class GPUConformationCache:
    """Cache paired conformations and reusable graph structure on one device."""

    @torch.no_grad()
    def __init__(self, dataset, device, repulsion_hops=3, chunk_size=256, verbose=True):
        started = time.monotonic()
        self.device = torch.device(device)
        if self.device.type != 'cuda':
            raise ValueError('GPUConformationCache requires a CUDA device')
        self.repulsion_hops = int(repulsion_hops)
        records = getattr(dataset, 'data', dataset)
        if not isinstance(records, (list, tuple)):
            records = [dataset[i] for i in range(len(dataset))]
        self.size = len(records)
        if not self.size:
            raise ValueError('Cannot cache an empty dataset')
        chunk_size = max(1, int(chunk_size))
        roles = []
        for reference in (False, True):
            suffix = '_r' if reference else ''
            node_counts = torch.tensor([getattr(x, 'atom_type' + suffix).numel() for x in records], dtype=torch.long)
            edge_counts = torch.tensor([getattr(x, 'edge_type' + suffix).numel() for x in records], dtype=torch.long)
            if bool((node_counts <= 0).any()):
                raise ValueError('Cached training requires a nonempty query and reference in each pair')
            roles.append(dict(
                atom_type=_cat([getattr(x, 'atom_type' + suffix) for x in records]),
                pos=torch.cat([getattr(x, 'pos' + suffix) for x in records]).contiguous(),
                edge_index=_cat([getattr(x, 'edge_index' + suffix) for x in records], width=2),
                edge_type=_cat([getattr(x, 'edge_type' + suffix) for x in records]),
                node_counts=node_counts, edge_counts=edge_counts,
                node_offsets=_offsets(node_counts), edge_offsets=_offsets(edge_counts),
                topology_parts=[], topology_type_parts=[], topology_count_parts=[]))
        pair_parts = []
        pair_count_parts = []
        for first in range(0, self.size, chunk_size):
            chunk = records[first:first + chunk_size]
            query = Batch.from_data_list([_graph_record(x) for x in chunk])
            reference = Batch.from_data_list([_graph_record(x, True) for x in chunk])
            context = prepare_graph_context(query, reference, self.repulsion_hops)
            topo_index, topo_types = context['topology']
            qmask = topo_index[0] < query.num_nodes
            for role_index, batch, mask, shift in ((0, query, qmask, 0),
                                                    (1, reference, ~qmask, query.num_nodes)):
                index = topo_index[:, mask] - shift
                graph_ids = batch.batch[index[0]]
                roles[role_index]['topology_parts'].append(index - batch.ptr[graph_ids].unsqueeze(0))
                roles[role_index]['topology_type_parts'].append(topo_types[mask])
                roles[role_index]['topology_count_parts'].append(torch.bincount(graph_ids, minlength=len(chunk)))
            pairs = context['repulsion_pairs']
            pair_graphs = query.batch[pairs[0]]
            pair_parts.append(pairs - query.ptr[pair_graphs].unsqueeze(0))
            pair_count_parts.append(torch.tensor(context['repulsion_counts'], dtype=torch.long))
            if verbose and (first == 0 or (first // chunk_size + 1) % 32 == 0 or first + len(chunk) == self.size):
                print(f'[GPU cache] prepared static graphs {first + len(chunk):,}/{self.size:,}', flush=True)

        self.roles = []
        for role in roles:
            topology_counts = _cat(role.pop('topology_count_parts'))
            role['topology_index'] = _cat(role.pop('topology_parts'), width=2)
            role['topology_type'] = _cat(role.pop('topology_type_parts'))
            role['topology_counts'] = topology_counts
            role['topology_offsets'] = _offsets(topology_counts)
            counts_cpu = {name: role[name] for name in ('node_counts', 'edge_counts', 'topology_counts')}
            # Counts stay on the CPU only for output sizes/shapes. Every value
            # used in model computations and all stored graph indices are CUDA.
            gpu = {name: value.to(self.device) for name, value in role.items()}
            gpu['counts_cpu'] = counts_cpu
            self.roles.append(gpu)
        self.pair_counts_cpu = _cat(pair_count_parts)
        self.pair_counts = self.pair_counts_cpu.to(self.device)
        self.pair_offsets = _offsets(self.pair_counts_cpu).to(self.device)
        self.pairs = _cat(pair_parts, width=2).to(self.device)
        torch.cuda.synchronize(self.device)
        tensors = [value for role in self.roles for value in role.values() if isinstance(value, torch.Tensor)]
        tensors += [self.pair_counts, self.pair_offsets, self.pairs]
        self.stats = dict(dataset_pairs=self.size, device=str(self.device),
                          repulsion_hops=self.repulsion_hops, chunk_size=chunk_size,
                          build_seconds=time.monotonic() - started,
                          device_tensor_bytes=sum(t.numel() * t.element_size() for t in tensors),
                          query_atoms=int(self.roles[0]['counts_cpu']['node_counts'].sum()),
                          reference_atoms=int(self.roles[1]['counts_cpu']['node_counts'].sum()),
                          cached_topology_edges=sum(int(role['counts_cpu']['topology_counts'].sum()) for role in self.roles),
                          cached_repulsion_pairs=int(self.pair_counts_cpu.sum()))
        if verbose:
            print(f"[GPU cache] ready: {self.stats['device_tensor_bytes'] / 2**30:.3f} GiB, "
                  f"{self.stats['build_seconds']:.2f}s", flush=True)

    def __len__(self):
        return self.size

    def _stream(self, counts, offsets, indices, counts_cpu):
        selected_counts = counts.index_select(0, indices)
        total = int(counts_cpu.sum())
        ptr = torch.cat((selected_counts.new_zeros(1), selected_counts.cumsum(0)))
        groups = torch.arange(indices.numel(), device=self.device).repeat_interleave(selected_counts, output_size=total)
        flat = torch.arange(total, device=self.device) - ptr[:-1][groups] + offsets[indices][groups]
        return flat, groups, ptr, total

    @staticmethod
    def _augment(pos, rotation, translation):
        if rotation is not None:
            # A 3x3 rotation must not silently use TF32; elementwise products
            # retain float32 geometry even when model matmul TF32 is enabled.
            pos = (pos[:, 0:1] * rotation[:, 0].unsqueeze(0)
                   + pos[:, 1:2] * rotation[:, 1].unsqueeze(0)
                   + pos[:, 2:3] * rotation[:, 2].unsqueeze(0))
        if translation is not None:
            pos = pos + translation
        return pos

    @torch.no_grad()
    def make_batch(self, graph_ids, rotation=None, translation=None):
        if isinstance(graph_ids, torch.Tensor) and graph_ids.device.type != 'cpu':
            raise ValueError('graph_ids must be CPU metadata; CUDA ids would require a device-to-host shape synchronization')
        ids_cpu = torch.as_tensor(graph_ids, dtype=torch.long, device='cpu').reshape(-1)
        if not ids_cpu.numel():
            raise ValueError('A GPU batch must contain at least one graph pair')
        if int(ids_cpu.min()) < 0 or int(ids_cpu.max()) >= self.size:
            raise IndexError('GPU cache graph index out of range')
        ids = ids_cpu.to(self.device)
        if rotation is not None:
            rotation = torch.as_tensor(rotation, dtype=torch.float32, device=self.device)
            if tuple(rotation.shape) != (3, 3):
                raise ValueError('rotation must have shape [3,3]')
        if translation is not None:
            translation = torch.as_tensor(translation, dtype=torch.float32, device=self.device)
            if tuple(translation.shape) != (3,):
                raise ValueError('translation must have shape [3]')
        batches = []
        topology = []
        cpu_counts = []
        for role in self.roles:
            counts = {name: value.index_select(0, ids_cpu) for name, value in role['counts_cpu'].items()}
            node_index, node_groups, node_ptr, n = self._stream(role['node_counts'], role['node_offsets'], ids,
                                                               counts['node_counts'])
            edge_index, edge_groups, _, _ = self._stream(role['edge_counts'], role['edge_offsets'], ids,
                                                          counts['edge_counts'])
            topo_index, topo_groups, _, _ = self._stream(role['topology_counts'], role['topology_offsets'], ids,
                                                          counts['topology_counts'])
            nodes_offset = node_ptr[:-1]
            batch = Batch(atom_type=role['atom_type'].index_select(0, node_index),
                          pos=self._augment(role['pos'].index_select(0, node_index), rotation, translation),
                          edge_index=role['edge_index'].index_select(1, edge_index) + nodes_offset[edge_groups],
                          edge_type=role['edge_type'].index_select(0, edge_index),
                          batch=node_groups, ptr=node_ptr)
            batch.num_nodes = n
            batch.num_graphs = ids_cpu.numel()
            batches.append(batch)
            topology.append((role['topology_index'].index_select(1, topo_index) + nodes_offset[topo_groups],
                             role['topology_type'].index_select(0, topo_index)))
            cpu_counts.append(counts['node_counts'])
        query, reference = batches
        pair_counts_cpu = self.pair_counts_cpu.index_select(0, ids_cpu)
        pair_index, pair_groups, _, _ = self._stream(self.pair_counts, self.pair_offsets, ids, pair_counts_cpu)
        pair_indices = self.pairs.index_select(1, pair_index) + query.ptr[:-1][pair_groups]
        B = ids_cpu.numel()
        max_q, max_r = int(cpu_counts[0].max()), int(cpu_counts[1].max())
        qcounts = query.ptr.diff()
        rcounts = reference.ptr.diff()
        qlocal = torch.arange(query.num_nodes, device=self.device) - query.ptr[:-1][query.batch]
        rlocal = torch.arange(reference.num_nodes, device=self.device) - reference.ptr[:-1][reference.batch]
        layout = dict(B=B, nq=query.num_nodes, nr=reference.num_nodes, max_q=max_q, max_r=max_r,
                      qslot=query.batch * max_q + qlocal,
                      rslot=reference.batch * max_r + rlocal,
                      mask_q=torch.arange(max_q, device=self.device)[None] < qcounts[:, None],
                      mask_r=torch.arange(max_r, device=self.device)[None] < rcounts[:, None])
        context = dict(topology=(torch.cat((topology[0][0], topology[1][0] + query.num_nodes), dim=1),
                                 torch.cat((topology[0][1], topology[1][1]))),
                       layout=layout, repulsion_pairs=pair_indices,
                       repulsion_counts=pair_counts_cpu.tolist())
        return query, reference, context


class GPUBatchLoader:
    """Epoch-reproducible random batches with GPU shared rigid augmentation."""
    def __init__(self, cache, batch_size, shuffle_generator, seed, drop_last=True):
        self.cache = cache
        self.batch_size = int(batch_size)
        if self.batch_size <= 0:
            raise ValueError('batch_size must be positive')
        self.shuffle_generator = shuffle_generator
        self.seed = int(seed)
        self.drop_last = bool(drop_last)
        self.epoch = 0
        self.augmentation_generator = torch.Generator(device='cpu')

    def __len__(self):
        return len(self.cache) // self.batch_size if self.drop_last else math.ceil(len(self.cache) / self.batch_size)

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def __iter__(self):
        generator = self.augmentation_generator
        generator.manual_seed((self.seed + 1000003 * self.epoch) % (2 ** 63))
        batch_ids = []
        for index in RandomSampler(range(len(self.cache)), generator=self.shuffle_generator):
            batch_ids.append(index)
            if len(batch_ids) == self.batch_size:
                yield self._make_augmented_batch(batch_ids, generator)
                batch_ids = []
        if batch_ids and not self.drop_last:
            yield self._make_augmented_batch(batch_ids, generator)

    def _make_augmented_batch(self, indices, generator):
        z = torch.randn(3, 3, generator=generator)
        rotation, triangular = torch.linalg.qr(z)
        diagonal = torch.diag(triangular)
        rotation = rotation * (diagonal / diagonal.abs()).unsqueeze(0)
        if torch.det(rotation) < 0:
            rotation[:, 0] *= -1
        translation = torch.randn(3, generator=generator) * .1
        return self.cache.make_batch(indices, rotation=rotation, translation=translation)
