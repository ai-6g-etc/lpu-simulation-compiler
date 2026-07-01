from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple, Union
import importlib


@dataclass
class InputModel:
    """Normalized frontend model container."""

    framework: str  # 'pytorch', 'tensorflow', 'onnx'
    model: Any
    example_inputs: Optional[Tuple[Any, ...]] = None
    input_shapes: Optional[List[Tuple[int, ...]]] = None
    dynamic_shapes: bool = False


class FrontendImporter:
    """Import PyTorch/TensorFlow models into an internal MLIR-like module.

    This is a toolchain stub. In a full build it calls torch-mlir / tensorflow-mlir
    and returns an MLIR module string. Here it produces a normalized graph that
    subsequent stages can lower.
    """

    def __init__(self):
        self._handlers: Dict[str, Callable[[InputModel], Dict[str, Any]]] = {
            "pytorch": self._import_pytorch,
            "tensorflow": self._import_tensorflow,
            "onnx": self._import_onnx,
            "graph": self._import_graph,
        }

    def import_model(self, model: InputModel) -> Dict[str, Any]:
        """Return a normalized graph dict: {ops, tensors, inputs, outputs}."""
        if model.framework not in self._handlers:
            raise ValueError(f"Unsupported framework: {model.framework}")
        return self._handlers[model.framework](model)

    def _import_pytorch(self, model: InputModel) -> Dict[str, Any]:
        if importlib.util.find_spec("torch") is None:
            raise RuntimeError("PyTorch is not installed.")
        import torch

        if not isinstance(model.model, torch.nn.Module):
            raise TypeError("PyTorch model must be a torch.nn.Module")

        # In production: torch_mlir.compile(model.model, example_inputs, output_type="linalg-on-tensors")
        scripted = torch.jit.trace(
            model.model,
            model.example_inputs or self._dummy_inputs(model.input_shapes),
        )
        graph = scripted.inlined_graph
        ops = self._parse_torch_graph(graph)
        return {
            "framework": "pytorch",
            "mlir": self._to_mlir_stub(ops, model),
            "ops": ops,
            "inputs": [str(i) for i in graph.inputs() if i.type() is not None],
            "outputs": [str(o) for o in graph.outputs()],
        }

    def _import_tensorflow(self, model: InputModel) -> Dict[str, Any]:
        if importlib.util.find_spec("tensorflow") is None:
            raise RuntimeError("TensorFlow is not installed.")
        return {
            "framework": "tensorflow",
            "mlir": "module { } // TF stub\n",
            "ops": [],
            "inputs": [],
            "outputs": [],
        }

    def _import_onnx(self, model: InputModel) -> Dict[str, Any]:
        return {
            "framework": "onnx",
            "mlir": "module { } // ONNX stub\n",
            "ops": [],
            "inputs": [],
            "outputs": [],
        }

    def _import_graph(self, model: InputModel) -> Dict[str, Any]:
        graph = model.model if isinstance(model.model, dict) else {}
        return {
            "framework": "graph",
            "mlir": self._to_mlir_stub(graph.get("ops", []), model),
            "ops": graph.get("ops", []),
            "inputs": graph.get("inputs", []),
            "outputs": graph.get("outputs", []),
        }

    def _parse_torch_graph(self, graph) -> List[Dict[str, Any]]:
        ops = []
        for node in graph.nodes():
            attrs = {}
            for k in node.attributeNames():
                try:
                    attrs[k] = node.s(k) if node.kindOf(k) == "s" else node.i(k)
                except Exception:
                    attrs[k] = None
            op = {
                "name": node.kind(),
                "inputs": [str(i) for i in node.inputs()],
                "outputs": [str(o) for o in node.outputs()],
                "attrs": attrs,
            }
            ops.append(op)
        return ops

    def _dummy_inputs(self, shapes: Optional[List[Tuple[int, ...]]]):
        if shapes is None:
            return (torch.randn(1, 3, 224, 224),) if importlib.util.find_spec("torch") else ()
        import torch

        return tuple(torch.randn(*s) for s in shapes)

    def _to_mlir_stub(self, ops: List[Dict[str, Any]], model: InputModel) -> str:
        lines = [
            'module attributes {lpu.target = "groq-like"} {',
            "  func.func @main(%arg0: tensor<?x?xf32>) -> tensor<?x?xf32> {",
        ]
        for i, op in enumerate(ops):
            lines.append(f"    // op[{i}] {op['name']}: {op['inputs']} -> {op['outputs']}")
        lines.append("    return %arg0 : tensor<?x?xf32>")
        lines.append("  }")
        lines.append("}")
        return "\n".join(lines) + "\n"
