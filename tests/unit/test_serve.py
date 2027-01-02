"""Serve mode (#241): each request gets the outputs of the reference executor, a `BATCH` link
runs items of several requests at once, and the limits (queue, timeout, errors) hold."""

from __future__ import annotations

import threading
import time
import weakref
from typing import Any, ClassVar

import pytest
import torch

from tysirai.core.executor import ExecutionError
from tysirai.core.model import GraphModel
from tysirai.core.node import Node
from tysirai.core.registry import register_node
from tysirai.core.schema.runtime import EdgeSpec
from tysirai.core.types import Port, Tensor, Text
from tysirai.runtime.serve import Busy, Server


@register_node("servetest.Affine@1")
class Affine(Node):
    """`y = 2 x + 1`, `delay` seconds per call; fails on an input below `low`."""

    inputs: ClassVar[dict[str, Port]] = {"x": Tensor("B", "D")}
    outputs: ClassVar[dict[str, Port]] = {"y": Tensor("B", "D", semantic="features")}
    rowwise: ClassVar[bool] = True

    def __init__(self) -> None:
        super().__init__()
        self.delay, self.low = 0.0, 0.0
        self.gate: threading.Event | None = None  # set: the call may finish
        self.calls: list[int] = []
        self.inference: list[bool] = []

    def forward(self, **inputs: Any) -> dict[str, Any]:
        x = inputs["x"]
        self.calls.append(len(x))
        self.inference.append(torch.is_inference_mode_enabled())
        if (x < self.low).any():
            raise ValueError("negative input")
        time.sleep(self.delay)
        if self.gate is not None:
            self.gate.wait(30)
        return {"y": 2 * x + 1}


@register_node("servetest.Bytes@1")
class Bytes(Node):
    """Reads three bytes per row: stricter than the graph input `features`."""

    inputs: ClassVar[dict[str, Port]] = {"x": Tensor("B", 3, dtype="uint8")}
    outputs: ClassVar[dict[str, Port]] = {"y": Tensor("B", "D", semantic="features")}

    def forward(self, **inputs: Any) -> dict[str, Any]:
        return {"y": inputs["x"].float()}


@register_node("servetest.Length@1")
class Length(Node):
    """The length of each string."""

    inputs: ClassVar[dict[str, Port]] = {"q": Text("B")}
    outputs: ClassVar[dict[str, Port]] = {"n": Tensor("B", semantic="features")}
    rowwise: ClassVar[bool] = True

    def forward(self, **inputs: Any) -> dict[str, Any]:
        return {"n": torch.tensor([float(len(q)) for q in inputs["q"]])}


def test_a_tuple_of_strings_is_batched_as_a_list() -> None:
    doc = {
        "schema": "graph/1",
        "inputs": {"q": "text"},
        "nodes": {"f": {"type": "servetest.Length@1", "inputs": {"q": "q"}}},
        "outputs": {"n": "f:n"},
        "runtime": {"edges": {"q": {"policy": "BATCH", "max": 4, "timeout_ms": 200}}},
    }
    words = ("a", "bb")
    with Server(GraphModel(doc)) as server:
        futures = [server.submit({"q": words}), server.submit({"q": ["ccc"]})]
        answers = [f.result(30)["n"].tolist() for f in futures]
    assert answers == [[1.0, 2.0], [3.0]]


def model(runtime: dict[str, Any] | None = None) -> GraphModel:
    doc: dict[str, Any] = {
        "schema": "graph/1",
        "inputs": {"x": "features"},
        "nodes": {"f": {"type": "servetest.Affine@1", "inputs": {"x": "x"}}},
        "outputs": {"y": "f:y"},
    }
    if runtime:
        doc["runtime"] = runtime
    return GraphModel(doc).eval()


def test_each_request_gets_its_outputs_and_requests_are_batched_together() -> None:
    m = model({"edges": {"x": {"policy": "BATCH", "max": 8, "timeout_ms": 50}}})
    affine = m.executor.node("f")
    affine.delay = 0.01  # requests pile up while a batch runs
    results: dict[tuple[int, int], torch.Tensor] = {}
    with Server(m) as server:

        def client(c: int) -> None:
            for r in range(5):
                x = torch.full((1 + (c + r) % 3, 4), float(10 * c + r))
                results[c, r] = x, server.infer({"x": x}, timeout=30)["y"]

        threads = [threading.Thread(target=client, args=(c,)) for c in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        stats = server.batched()["x"]
    assert len(results) == 40
    for x, y in results.values():
        assert torch.equal(y, 2 * x + 1)  # the outputs of eager, request by request
        assert y.untyped_storage().nbytes() == y.nbytes  # not a view of the whole batch
    assert stats["items"] == 40 and stats["largest"] > 1  # a call ran several requests
    assert max(affine.calls) > 3  # rows of several requests in one call


def test_requests_of_different_sizes_share_a_batch() -> None:
    m = model({"edges": {"x": {"policy": "BATCH", "max": 4, "timeout_ms": 5000}}})
    inputs = [torch.full((2, d), float(i)) for i, d in enumerate((3, 5, 3, 5))]
    with Server(m) as server:
        futures = [server.submit({"x": x}) for x in inputs]
        for x, future in zip(inputs, futures, strict=True):
            assert torch.equal(future.result(30)["y"], 2 * x + 1)
        stats = server.batched()["x"]
    assert (stats["batches"], stats["groups"]) == (1, 2)
    assert m.executor.node("f").calls == [4, 4]


def test_a_full_queue_and_a_late_request() -> None:
    m = model()
    m.executor.node("f").delay = 0.3
    with Server(m, max_pending=2) as server:
        first = server.submit({"x": torch.ones(1, 2)})
        queued = server.submit({"x": torch.ones(1, 2)}, timeout=0.05)  # runs after `first`
        with pytest.raises(Busy):
            server.submit({"x": torch.ones(1, 2)}, wait=0)
        assert torch.equal(first.result(5)["y"], torch.full((1, 2), 3.0))
        with pytest.raises(TimeoutError):
            queued.result(5)


def test_a_node_error_fails_its_request_and_the_server_goes_on(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with Server(model()) as server:
        with pytest.raises(Exception, match="a node failed while this request"):
            server.infer({"x": -torch.ones(1, 2)}, timeout=30)
        assert "negative input" in caplog.text  # the error itself goes to the log only
        assert torch.equal(
            server.infer({"x": torch.zeros(1, 2)}, timeout=30)["y"], torch.ones(1, 2)
        )


def test_requests_that_cannot_be_answered_are_refused() -> None:
    with pytest.raises(ValueError, match="LIFO"):
        Server(model(), edges={"x": EdgeSpec(policy="LIFO")})
    with pytest.raises(ValueError, match="CONSTANT"):
        Server(model(), edges={"x": EdgeSpec(policy="CONSTANT")})
    with Server(model()) as server, pytest.raises(ValueError, match="missing"):
        server.submit({"z": torch.ones(1, 2)})
    with pytest.raises(RuntimeError, match="closed"):
        server.submit({"x": torch.ones(1, 2)})


def test_close_answers_the_queued_requests() -> None:
    server = Server(model())
    futures = [server.submit({"x": torch.full((1, 2), float(i))}) for i in range(10)]
    server.close()
    assert [f.result(0)["y"][0, 0].item() for f in futures] == [2 * i + 1 for i in range(10)]


def test_requests_run_without_gradients() -> None:
    with torch.inference_mode():
        x = torch.ones(1, 2)  # a tensor made in inference mode, as by a reader
    m = model()
    with Server(m) as server:
        y = server.infer({"x": x}, timeout=30)["y"]
    assert m.executor.node("f").inference == [True] and torch.equal(y, torch.full((1, 2), 3.0))


def test_each_failed_request_gets_its_own_error() -> None:
    m = model({"edges": {"x": {"policy": "BATCH", "max": 4, "timeout_ms": 200}}})
    with Server(m) as server:
        futures = [server.submit({"x": -torch.ones(1, 2)}) for _ in range(3)]
        errors = [f.exception(30) for f in futures]
    assert all(e is not None and "a node failed" in str(e) for e in errors)
    assert len({id(e) for e in errors}) == 3 and all(e.__traceback__ is None for e in errors)


def test_the_timeout_bounds_the_wait_for_a_place() -> None:
    m = model()
    m.executor.node("f").delay = 1.0
    with Server(m, max_pending=1) as server:
        server.submit({"x": torch.ones(1, 2)})
        began = time.monotonic()
        with pytest.raises(TimeoutError):
            server.infer({"x": torch.ones(1, 2)}, timeout=0.05)
        assert time.monotonic() - began < 0.5
        with pytest.raises(Busy):
            server.submit({"x": torch.ones(1, 2)}, timeout=5, wait=0)


def test_a_result_that_cannot_be_copied_fails_its_request_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tysirai.runtime.serve import server as module

    copy = module._owned

    def owned(value: Any) -> Any:
        if isinstance(value, dict) and float(value["y"][0, 0]) == 5.0:  # the request x = 2
            raise MemoryError("no memory for the copy")
        return copy(value)

    monkeypatch.setattr(module, "_owned", owned)
    with Server(model()) as server:
        futures = [server.submit({"x": torch.full((1, 2), float(i))}) for i in range(4)]
        errors = [f.exception(30) for f in futures]
    assert [e is None for e in errors] == [True, True, False, True]
    assert "could not be copied" in str(errors[2])
    nested = copy({"a": [torch.arange(4)[:2]], "b": (torch.arange(4)[2:],)})
    assert all(t.untyped_storage().nbytes() == t.nbytes for t in (nested["a"][0], nested["b"][0]))


def test_the_checked_edges_are_the_edges_that_run() -> None:
    spec = EdgeSpec(policy="FIFO")
    with Server(model(), edges={"x": spec}) as server:
        spec.policy = "CONSTANT"  # a change after the check does not reach the server
        assert server.stream.edges["x"].policy == "FIFO"
        assert torch.equal(
            server.infer({"x": torch.ones(1, 2)}, timeout=30)["y"], 3 * torch.ones(1, 2)
        )


def test_a_callback_can_submit_again_at_capacity() -> None:
    again: list[Any] = []
    called = threading.Event()

    def submit_again(_: Any) -> None:
        try:
            again.append(server.submit({"x": torch.ones(1, 2)}, wait=0))
        except Exception as exc:  # Busy, if the place were still held
            again.append(exc)
        called.set()

    with Server(model(), max_pending=1) as server:
        server.submit({"x": torch.ones(1, 2)}).add_done_callback(submit_again)
        assert called.wait(30)
        assert again[0].result(30)["y"].shape == (1, 2)  # the place was freed first


def test_close_wakes_a_client_waiting_for_a_place() -> None:
    m = model()
    gate = m.executor.node("f").gate = threading.Event()  # the first request holds the place
    server = Server(m, max_pending=1)
    first = server.submit({"x": torch.ones(1, 2)})
    seen: list[BaseException] = []

    def client() -> None:
        try:
            server.submit({"x": torch.ones(1, 2)})
        except RuntimeError as exc:
            seen.append(exc)

    thread = threading.Thread(target=client)
    thread.start()
    thread.join(0.2)
    assert thread.is_alive() and not first.done()  # waiting: the only place is held
    closer = threading.Thread(target=server.close)  # close waits for the first request
    closer.start()
    thread.join(5)
    assert not thread.is_alive() and "closed" in str(seen[0])
    gate.set()
    closer.join(30)
    assert first.result(0)["y"].shape == (1, 2)


def test_the_device_is_normalized_before_the_model_moves(monkeypatch: pytest.MonkeyPatch) -> None:
    from tysirai import devices

    seen: list[Any] = []
    monkeypatch.setattr(devices, "as_device", lambda d: seen.append(d) or torch.device("cpu"))
    with Server(model(), device="alias") as server:
        assert server.infer({"x": torch.ones(1, 2)})["y"].shape == (1, 2)
    assert seen == ["alias"]


def test_the_server_puts_the_model_in_eval_mode() -> None:
    doc = {
        "schema": "graph/1",
        "inputs": {"x": "features"},
        "nodes": {
            "drop": {"type": "torch.nn.Dropout", "args": {"p": 0.5}, "inputs": {"x": "x"}},
            "head": {
                "type": "cls.LinearHead@1",
                "args": {"in_features": 64, "num_classes": 3},
                "inputs": {"features": "drop:out"},
            },
        },
        "outputs": {"y": "head:logits"},
    }
    m = GraphModel(doc).train()  # as `tysirai.build` gives it
    x = torch.ones(1, 64)
    expected = m.executor.node("head").fc(x)  # without dropout
    with Server(m) as server:
        first, second = (server.infer({"x": x}, timeout=30)["y"] for _ in range(2))
    assert not m.training and torch.equal(first, second)
    torch.testing.assert_close(first, expected)


def test_a_malformed_request_is_refused_alone() -> None:
    m = model({"edges": {"x": {"policy": "BATCH", "max": 4, "timeout_ms": 200}}})
    with Server(m) as server:
        for bad, why in (
            ([1.0, 2.0], "expected a tensor"),
            (torch.ones(2), "expected Tensor"),
            (torch.ones(1, 2, 3), "expected Tensor"),
        ):
            with pytest.raises(ValueError, match=why):
                server.submit({"x": bad})
        assert torch.equal(
            server.infer({"x": torch.zeros(1, 2)}, timeout=30)["y"], torch.ones(1, 2)
        )


def test_check_input_of_text_ragged_and_dtype() -> None:
    from tysirai.core.types import ELLIPSIS, Chat
    from tysirai.runtime.serve.server import _check_input

    _check_input("q", Text("B"), False, ["a", "b"])
    with pytest.raises(ValueError, match="list of strings"):
        _check_input("q", Text("B"), False, "ab")
    image = Tensor("B", "C", "H", "W")
    _check_input("i", image, True, [torch.ones(3, 4, 5), torch.ones(3, 6, 7)])
    with pytest.raises(ValueError, match="expected Tensor"):
        _check_input("i", image, True, [torch.ones(4, 5)])
    with pytest.raises(ValueError, match="expected a tensor"):
        _check_input("i", image, False, [torch.ones(3, 4, 5)])  # not ragged: one tensor
    with pytest.raises(ValueError, match="empty batch"):
        _check_input("i", image, True, [])  # refused before the stream, not in a node
    with pytest.raises(ValueError, match="empty batch"):
        _check_input("i", image, False, torch.ones(0, 3, 4, 5))
    tokens = Tensor("B", "T", dtype="int64")
    with pytest.raises(ValueError, match="dtype int64"):
        _check_input("t", tokens, False, torch.ones(1, 3))
    _check_input("t", Tensor("B", ELLIPSIS), False, torch.ones(1, 2, 3, 4))
    with pytest.raises(ValueError, match="expected Tensor"):
        _check_input("f", Tensor("B", 3), False, torch.ones(1, 4))
    last = Tensor("B", ELLIPSIS, 3)  # fixed sizes after `...` are checked too
    _check_input("e", last, False, torch.ones(1, 5, 3))
    with pytest.raises(ValueError, match="expected Tensor"):
        _check_input("e", last, False, torch.ones(1, 5, 4))
    with pytest.raises(ValueError, match="expected Tensor"):
        _check_input("e", Tensor("B", 2, ELLIPSIS), False, torch.ones(1, 3, 4))
    chat = [[{"role": "user", "content": [{"type": "text", "text": "hi"}]}]]
    _check_input("c", Chat("B"), False, chat)
    for bad in ("hi", ["hi"], [[{"content": "hi"}]]):
        with pytest.raises(ValueError, match="list of chats"):
            _check_input("c", Chat("B"), False, bad)


def test_the_ports_of_the_reading_nodes_are_checked_too() -> None:
    doc = {
        "schema": "graph/1",
        "inputs": {"x": "features"},
        "nodes": {"f": {"type": "servetest.Bytes@1", "inputs": {"x": "x"}}},
        "outputs": {"y": "f:y"},
    }
    with Server(GraphModel(doc)) as server:
        with pytest.raises(ValueError, match="dtype uint8"):
            server.submit({"x": torch.ones(1, 3)})
        with pytest.raises(ValueError, match="expected Tensor"):
            server.submit({"x": torch.ones(1, 4, dtype=torch.uint8)})
        y = server.infer({"x": torch.ones(1, 3, dtype=torch.uint8)}, timeout=30)["y"]
    assert torch.equal(y, torch.ones(1, 3))


@register_node("servetest.Sum@1")
class Sum(Node):
    """`a + b` by row, and `c` once per item: it may have another number of rows."""

    inputs: ClassVar[dict[str, Port]] = {
        "a": Tensor("B", "D"),
        "b": Tensor("B", "D"),
        "c": Tensor("B", "D"),
    }
    outputs: ClassVar[dict[str, Port]] = {"y": Tensor("B", "D", semantic="features")}
    item_inputs: ClassVar[frozenset[str]] = frozenset({"c"})

    def forward(self, **inputs: Any) -> dict[str, Any]:
        return {"y": inputs["a"] + inputs["b"] + inputs["c"].sum()}


@register_node("servetest.Same@1")
class Same(Node):
    """Gives `x` back; it has one weight, so it is on a device."""

    inputs: ClassVar[dict[str, Port]] = {"x": Tensor("B", "D")}
    outputs: ClassVar[dict[str, Port]] = {"y": Tensor("B", "D", semantic="features")}

    def __init__(self) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(1))
        self.seen: list[str] = []

    def forward(self, **inputs: Any) -> dict[str, Any]:
        self.seen.append(inputs["x"].device.type)
        return {"y": inputs["x"]}


def chain(edges: dict[str, Any] | None = None) -> GraphModel:
    """Two nodes, `f` then `g`, each in its own executor."""
    affine = {"type": "servetest.Affine@1"}
    return GraphModel(
        {
            "schema": "graph/1",
            "inputs": {"x": "features"},
            "nodes": {
                "f": {**affine, "inputs": {"x": "x"}},
                "g": {**affine, "inputs": {"x": "f:y"}},
            },
            "outputs": {"y": "g:y"},
            "runtime": {"edges": edges or {}},
        }
    )


BATCHED = {"policy": "BATCH", "max": 3, "timeout_ms": 5000}


@pytest.mark.parametrize(
    "edges", [{}, {"x": BATCHED}, {"f:y": BATCHED}, {"x": BATCHED, "f:y": BATCHED}]
)
@pytest.mark.parametrize("bad", [-1.0, -0.25])  # fails in `f`, or gives `f` a good answer
def test_a_bad_request_of_one_client_does_not_fail_the_others(
    edges: dict[str, Any], bad: float
) -> None:
    m = chain(edges)
    if bad == -0.25:  # `f` takes it, and `g` fails on 2 x + 1 = 0.5
        m.executor.node("f").low, m.executor.node("g").low = -1.0, 0.75
    with Server(m) as server:
        futures = [server.submit({"x": torch.full((2, 3), x)}) for x in (1.0, bad, 2.0)]
        errors = [f.exception(30) for f in futures]
        assert [e is None for e in errors] == [True, False, True]
        assert "a node failed" in str(errors[1]) and "negative input" in str(errors[1])
        for x, future in ((1.0, futures[0]), (2.0, futures[2])):
            assert torch.equal(future.result(0)["y"], torch.full((2, 3), 4 * x + 3))
        # the same stream goes on, and the places of all requests are free again
        later = [server.submit({"x": torch.full((1, 3), 1.0)}, wait=0) for _ in range(3)]
        assert all(torch.equal(f.result(30)["y"], torch.full((1, 3), 7.0)) for f in later)


def test_only_a_failed_batch_runs_again_request_by_request() -> None:
    m = model({"edges": {"x": {"policy": "BATCH", "max": 4, "timeout_ms": 5000}}})
    sizes = (3, 5, 3, 5)
    with Server(m) as server:
        futures = [
            server.submit({"x": torch.full((1, d), -1.0 if i == 2 else 1.0)})
            for i, d in enumerate(sizes)
        ]
        assert [f.exception(30) is None for f in futures] == [True, True, False, True]
    assert sorted(m.executor.node("f").calls) == [1, 1, 2, 2]  # the group of size 5 ran once


def test_requests_of_two_dtypes_in_one_batch_get_their_answers() -> None:
    m = model({"edges": {"x": {"policy": "BATCH", "max": 2, "timeout_ms": 5000}}})
    with Server(m) as server:
        futures = [
            server.submit({"x": torch.ones(1, 2, dtype=d)}) for d in (torch.float, torch.half)
        ]
        assert [f.result(30)["y"].dtype for f in futures] == [torch.float, torch.half]


def test_different_batch_sizes_are_refused_by_submit() -> None:
    doc = {
        "schema": "graph/1",
        "inputs": {"a": "features", "b": "features", "c": "features"},
        "nodes": {"s": {"type": "servetest.Sum@1", "inputs": {"a": "a", "b": "b", "c": "c"}}},
        "outputs": {"y": "s:y"},
    }
    one, two = torch.ones(1, 3), torch.ones(2, 3)
    with Server(GraphModel(doc)) as server:
        with pytest.raises(ValueError, match=r"node 's' .*'a': 2, 'b': 1"):
            server.submit({"a": two, "b": one, "c": two})
        y = server.infer({"a": two, "b": two, "c": one}, timeout=30)["y"]  # `c` is per item
    assert torch.equal(y, torch.full((2, 3), 5.0))


@pytest.mark.parametrize("device", ["meta", None])  # None: the model is there already
def test_the_inputs_go_to_the_device_of_the_model(device: str | None) -> None:
    doc = {
        "schema": "graph/1",
        "inputs": {"x": "features"},
        "nodes": {"f": {"type": "servetest.Same@1", "inputs": {"x": "x"}}},
        "outputs": {"y": "f:y"},
    }
    m = GraphModel(doc)
    if device is None:
        m.to("meta")  # a device that each computer has
    with Server(m, device=device) as server:
        assert server.infer({"x": torch.ones(1, 2)}, timeout=30)["y"].device.type == "meta"
    assert m.executor.node("f").seen == ["meta"]


@register_node("servetest.Chosen@1")
class Chosen(Node):
    """The rows of `x` that `keep` marks, as a split node."""

    kind: ClassVar[str] = "split"
    unit: ClassVar[str | None] = "face"
    inputs: ClassVar[dict[str, Port]] = {"x": Tensor("B", "D"), "keep": Tensor("B", "K")}
    outputs: ClassVar[dict[str, Port]] = {"y": Tensor("B", "D", semantic="features")}

    def forward(self, **inputs: Any) -> dict[str, Any]:
        return {"y": inputs["x"][inputs["keep"][:, 0] > 0]}


def test_different_batch_sizes_of_a_split_are_refused_by_submit() -> None:
    reads = {"x": "x", "keep": "keep"}
    doc = {
        "schema": "graph/1",
        "inputs": {"x": "features", "keep": "features"},
        "nodes": {"s": {"type": "servetest.Chosen@1", "inputs": reads}},
        "outputs": {"y": "s:y"},
    }
    with Server(GraphModel(doc)) as server:
        with pytest.raises(ValueError, match=r"node 's' .*'keep': 1, 'x': 2"):
            server.submit({"x": torch.ones(2, 3), "keep": torch.ones(1, 1)})
        found = server.infer({"x": torch.ones(2, 3), "keep": torch.ones(2, 1)}, timeout=30)
    assert found["y"].shape == (2, 3)


def test_a_request_that_expires_while_its_inputs_move_is_not_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import tysirai.runtime.serve.server as module

    def slow(inputs: dict[str, Any], device: Any) -> dict[str, Any]:
        time.sleep(0.3)
        return inputs

    monkeypatch.setattr(module, "_moved", slow)
    m = model()
    with Server(m, device="cpu") as server:
        future = server.submit({"x": torch.ones(1, 2)}, timeout=0.1)
        assert isinstance(future.exception(30), TimeoutError)
    assert m.executor.node("f").calls == []


def test_a_request_that_fails_after_its_timeout_gets_the_timeout() -> None:
    m = chain()
    m.executor.node("f").delay, m.executor.node("g").low = 0.3, 10.0
    with Server(m) as server:
        future = server.submit({"x": torch.ones(1, 2)}, timeout=0.1)
        assert isinstance(future.exception(30), TimeoutError)


@register_node("servetest.Full@1")
class Full(Node):
    """Has room for one row, of values up to `most`."""

    inputs: ClassVar[dict[str, Port]] = {"x": Tensor("B", "D")}
    outputs: ClassVar[dict[str, Port]] = {"y": Tensor("B", "D", semantic="features")}
    rowwise: ClassVar[bool] = True

    def __init__(self) -> None:
        super().__init__()
        self.most = 100.0
        self.held: list[weakref.ref[torch.Tensor]] = []
        self.free: list[bool] = []

    def forward(self, **inputs: Any) -> dict[str, Any]:
        y = 2 * inputs["x"]
        if len(y) > 1 or y.max() > self.most:
            self.held = [weakref.ref(y), weakref.ref(inputs["x"])]
            raise torch.OutOfMemoryError("no room")
        self.free.append(all(ref() is None for ref in self.held))
        return {"y": y}


def test_the_memory_of_a_failed_batch_is_free_when_its_requests_run_alone() -> None:
    doc = {
        "schema": "graph/1",
        "inputs": {"x": "features"},
        "nodes": {"f": {"type": "servetest.Full@1", "inputs": {"x": "x"}}},
        "outputs": {"y": "f:y"},
        "runtime": {"edges": {"x": BATCHED}},
    }
    m = GraphModel(doc)
    with Server(m) as server:
        futures = [server.submit({"x": torch.full((1, 2), float(i))}) for i in range(3)]
        assert [f.result(30)["y"][0, 0].item() for f in futures] == [0.0, 2.0, 4.0]
        assert m.executor.node("f").free == [True, True, True]
        # also that of a request that fails alone, when the ones after it run
        futures = [server.submit({"x": torch.full((1, 2), x)}) for x in (0.0, 60.0, 1.0, 2.0)]
        assert isinstance(futures[1].exception(30), ExecutionError)
        assert [futures[i].result(30)["y"][0, 0].item() for i in (0, 2, 3)] == [0.0, 2.0, 4.0]
    assert m.executor.node("f").free == [True] * 6
