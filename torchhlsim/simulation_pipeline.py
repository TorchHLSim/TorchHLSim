"""Read and prepare DAGs in parallel and assemble same-shape scheduling batches."""
from collections import deque
from concurrent.futures import ProcessPoolExecutor
import pickle
import warnings

import torch
import torch.nn.functional as F
from torch_geometric.data import Data

from .data_utils import group_dags_by_shape, parse_task_comm_file, validate_samples


_CHUNK_SIZE = 256
_BUFFER_BYTES = 512 * 1024 * 1024


def _init_worker():
    torch.set_num_threads(1)


@torch.no_grad()
def _prepare_chunk(paths, dag_parser):
    parser = dag_parser or parse_task_comm_file
    samples = []
    for path in paths:
        try:
            data = parser(path)
            if not isinstance(data, Data):
                raise TypeError("The DAG parser must return torch_geometric.data.Data")
            for field in ("x", "edge_index", "edge_attr", "task_order"):
                if getattr(data, field).device.type != "cpu":
                    raise ValueError(f"{field} must be a CPU tensor")
        except Exception as exc:
            raise ValueError(f"{path.name}: failed to parse: {exc}") from exc
        samples.append({"name": path.name, "data": data})
    ids_by_name = validate_samples(samples)
    duplicates = sum(sample["data"].duplicate_edges for sample in samples)
    affected = sum(sample["data"].duplicate_edges > 0 for sample in samples)
    try:
        groups = group_dags_by_shape(samples, device=torch.device("cpu"))
    except Exception as exc:
        raise ValueError(f"{paths[0].name} to {paths[-1].name}: failed to prepare data: {exc}") from exc

    packed = []
    for shape, group in groups.items():
        arrays = {key: value.numpy() for key, value in group.items() if key != "names"}
        packed.append((shape, group["names"], [ids_by_name[name] for name in group["names"]], arrays))
    return packed, duplicates, affected


def _combine_parts(parts, device):
    names = [name for part in parts for name in part[0]]
    ids = [task_ids for part in parts for task_ids in part[1]]
    max_k = max(part[2]["succ_idx_batch"].shape[2] for part in parts)
    group = {"names": names}
    for key in parts[0][2]:
        tensors = [torch.from_numpy(part[2][key]) for part in parts]
        if key in ("succ_idx_batch", "succ_mask_batch", "succ_comm_batch"):
            tensors = [
                F.pad(tensor, (0, max_k - tensor.shape[2])) if tensor.shape[2] != max_k else tensor
                for tensor in tensors
            ]
        tensor = tensors[0] if len(tensors) == 1 else torch.cat(tensors, dim=0)
        group[key] = tensor.to(device)
    return group, ids


def pipeline_groups(paths, device, batch_size, workers, ids_by_name, dag_parser=None, report_batches=False):
    """Yield same-shape batches; the process pool and buffers are bounded, and errors propagate to the caller."""
    if batch_size <= 0:
        raise ValueError("batch size must be greater than 0")
    if workers <= 0:
        raise ValueError("pipeline workers must be greater than 0")
    if not paths:
        raise ValueError("No DAGs to simulate")
    names = set()
    for path in paths:
        if path.name in names:
            raise ValueError(f"Duplicate DAG file name in the pipeline input: {path.name}")
        names.add(path.name)
    if dag_parser is not None:
        try:
            pickle.dumps(dag_parser)
        except (pickle.PickleError, TypeError, AttributeError) as exc:
            raise ValueError("A custom DAG parser for the pipeline must be picklable") from exc

    buckets = {}
    buffered_count = 0
    buffered_bytes = 0
    duplicate_count = 0
    affected_count = 0
    batch_sizes = []

    def take_batch(shape):
        nonlocal buffered_count, buffered_bytes
        bucket = buckets[shape]
        parts = []
        remaining = min(batch_size, bucket["count"])
        while remaining:
            names, ids, arrays = bucket["parts"].popleft()
            taken = min(remaining, len(names))
            selected = {key: value[:taken] for key, value in arrays.items()}
            parts.append((names[:taken], ids[:taken], selected))
            if taken < len(names):
                rest = {key: value[taken:] for key, value in arrays.items()}
                bucket["parts"].appendleft((names[taken:], ids[taken:], rest))
            consumed_bytes = sum(value.nbytes for value in selected.values())
            buffered_count -= taken
            buffered_bytes -= consumed_bytes
            bucket["count"] -= taken
            remaining -= taken
        if not bucket["count"]:
            del buckets[shape]
        group, ids = _combine_parts(parts, device)
        ids_by_name.update(zip(group["names"], ids))
        batch_sizes.append(len(group["names"]))
        return group

    chunk_size = min(_CHUNK_SIZE, batch_size)
    chunks = iter(paths[i:i + chunk_size] for i in range(0, len(paths), chunk_size))
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker) as pool:
        pending = deque()

        def submit_next():
            chunk = next(chunks, None)
            if chunk is not None:
                pending.append(pool.submit(_prepare_chunk, chunk, dag_parser))

        for _ in range(workers * 2):
            submit_next()
        while pending:
            packed, duplicates, affected = pending.popleft().result()
            submit_next()
            duplicate_count += duplicates
            affected_count += affected
            for shape, names, ids, arrays in packed:
                bucket = buckets.setdefault(shape, {"parts": deque(), "count": 0})
                bucket["parts"].append((names, ids, arrays))
                bucket["count"] += len(names)
                buffered_count += len(names)
                buffered_bytes += sum(value.nbytes for value in arrays.values())
                while shape in buckets and buckets[shape]["count"] >= batch_size:
                    yield take_batch(shape)
                while buckets and (buffered_count >= 8 * batch_size or buffered_bytes >= _BUFFER_BYTES):
                    largest = max(buckets, key=lambda key: buckets[key]["count"])
                    yield take_batch(largest)
        while buckets:
            largest = max(buckets, key=lambda key: buckets[key]["count"])
            yield take_batch(largest)

    if duplicate_count:
        warnings.warn(
            f"Merged {duplicate_count} duplicate edges with identical communication costs in {affected_count} DAGs",
            stacklevel=2,
        )
    if report_batches:
        print(
            f"Pipeline batches: {len(batch_sizes)}; mean size {sum(batch_sizes) / len(batch_sizes):.1f}; "
            f"min {min(batch_sizes)}; max {max(batch_sizes)}",
            flush=True,
        )
