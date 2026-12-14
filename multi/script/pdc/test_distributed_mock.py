"""CPU process mock for rank coordination; not a PyTorch gradient/NCCL test."""
import importlib.util
import multiprocessing as mp
from pathlib import Path
import sys
import types
import ast
import tempfile
from package import stage


def worker(rank, shared, barrier):
    def broadcast(values, src):
        if rank == src:
            shared["broadcast"] = values[0]
        barrier.wait()
        values[0] = shared["broadcast"]
        barrier.wait()

    dist = types.ModuleType("torch.distributed")
    dist.is_available = lambda: True
    dist.is_initialized = lambda: True
    dist.get_rank = lambda: rank
    dist.get_world_size = lambda: 2
    dist.broadcast_object_list = broadcast

    class Sampler:
        def __init__(self, dataset, shuffle, drop_last):
            self.indices = list(range(len(dataset)))[rank::2]
            self.drop_last = drop_last
        def set_epoch(self, index):
            self.epoch = index

    class DDP:
        def __init__(self, model, **kwargs):
            self.module = model

    torch = types.ModuleType("torch")
    torch.distributed = dist
    modules = {"torch": torch, "torch.distributed": dist}
    for name in ("torch.nn", "torch.nn.parallel", "torch.utils",
                 "torch.utils.data", "torch.utils.data.distributed"):
        modules[name] = types.ModuleType(name)
    modules["torch.nn.parallel"].DistributedDataParallel = DDP
    modules["torch.utils.data.distributed"].DistributedSampler = Sampler
    sys.modules.update(modules)
    path = Path(__file__).resolve().parents[2] / "utils/distributed.py"
    spec = importlib.util.spec_from_file_location("distributed_test", path)
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    options = helper.sampling(list(range(8)), True)
    sampler = options["sampler"]
    helper.epoch(types.SimpleNamespace(sampler=sampler), 3)
    assert sampler.epoch == 3 and sampler.drop_last and not options["shuffle"]
    shared["samples" + str(rank)] = sampler.indices
    assert helper.sampling(list(range(8)), False) == {"shuffle": False}

    @helper.rank0_evaluation
    def evaluate(model):
        assert rank == 0 and model == "unwrapped"
        shared["evaluations"] = shared.get("evaluations", 0) + 1
        return {"metric": 0.5}
    result = evaluate(DDP("unwrapped"))
    assert result == {"metric": 0.5}
    shared["result" + str(rank)] = result


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    sources = [root / "preprocessData.py"]
    for directory in ("rec", "utils", "config", "script/pdc"):
        sources.extend((root / directory).rglob("*.py"))
    for source in sources:
        ast.parse(source.read_text(), filename=str(source))
    print("PASS: Python static syntax (%d files)" % len(sources))
    with tempfile.TemporaryDirectory() as parent:
        packaged = stage(root, parent)
        names = [path.relative_to(packaged) for path in packaged.rglob("*")
                 if path.is_file()]
        assert (packaged / ".pdcignore").is_file()
        assert (packaged / "rec/transformer/GR_T5.py").is_file()
        assert (packaged / "encode_news.py").is_file()
        assert (packaged / "script/pdc/run.sh").is_file()
        assert (packaged / "script/pdc/run_pipeline.py").is_file()
        assert (packaged / "script/pdc/run_inputs.py").is_file()
        for name in names:
            assert not any(part in (".git", ".local", "private", "tmp", "ckpt", "runs")
                           for part in name.parts)
            assert name.suffix in (".py", ".sh", ".txt", "") or name == Path("README.md")
        print("PASS: code-only package (%d files), no private/git/data/artifacts" % len(names))
    ctx = mp.get_context("spawn")
    with ctx.Manager() as manager:
        shared = manager.dict()
        barrier = ctx.Barrier(2, timeout=15)
        processes = [ctx.Process(target=worker, args=(rank, shared, barrier))
                     for rank in range(2)]
        for process in processes:
            process.start()
        for process in processes:
            process.join(20)
            if process.is_alive():
                process.terminate()
                raise RuntimeError("Mock timed out")
            assert process.exitcode == 0
        assert not set(shared["samples0"]) & set(shared["samples1"])
        assert sorted(shared["samples0"] + shared["samples1"]) == list(range(8))
        assert shared["evaluations"] == 1
        print("PASS: two CPU mock ranks, disjoint samples, set_epoch, rank0 evaluation/broadcast")
