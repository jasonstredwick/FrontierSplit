import dataclasses
import torch
import torch.fx

from frontiersplit.models import selector as fs_selector
from frontiersplit.models import types as fs_types
from frontiersplit.models import validation as fs_validation


@dataclasses.dataclass(frozen=True, kw_only=True)
class Ref:
    target: fs_types.NonEmptyStr

    def __post_init__(self) -> None:
        fs_validation.ValidateTypes(obj=self)
        if "*" in self.target or any(ch.isspace() for ch in self.target):
            raise ValueError(f"Ref.target must be a concrete selector without globs or whitespace, got {self.target!r}")


@dataclasses.dataclass(frozen=True, kw_only=True)
class Term(fs_selector.Selectable):
    def __post_init__(self) -> None:
        if type(self) is Term:
            raise TypeError("Term cannot be instantiated directly; use a concrete DSL term subclass")
        fs_validation.ValidateTypes(obj=self)

    def Lower(self, *, graph: torch.fx.Graph) -> torch.fx.Node | None:
        sel = fs_selector.GenerateInstance(indices=(), selector=self.selector)
        out = self._Lower(graph=graph)
        if out is not None:
            if not isinstance(out.type, tuple) or not out.type:
                raise RuntimeError(f"{type(self).__name__}._Lower returned a node without a selector tuple.")
            if sel not in out.type:
                out.type = (*out.type, sel)
        return out

    def _Lower(self, *, graph: torch.fx.Graph) -> torch.fx.Node | None:
        raise NotImplementedError

    def _Flatten(self, *, selector: fs_selector.Selector) -> str:
        return str(selector).replace(".", "_").replace("[", "_").replace("]", "")

    def _ResolveRef(self, *, graph: torch.fx.Graph, ref: Ref) -> torch.fx.Node:
        target_sel = fs_selector.Selector(path=ref.target)
        matches = [n for n in graph.nodes if n.type is not None and target_sel in n.type]
        if len(matches) != 1:
            raise ValueError(f"{self.selector} could not resolve reference {ref.target!r} in graph.")
        return matches[0]


@dataclasses.dataclass(frozen=True, kw_only=True)
class PipelineTerm(Term):
    src: Ref | None = None

    def __post_init__(self) -> None:
        if type(self) is PipelineTerm:
            raise TypeError("PipelineTerm cannot be instantiated directly; use a concrete pipeline term subclass")
        super().__post_init__()

    def Lower(self, *, graph: torch.fx.Graph, indices: tuple[int, ...], x: torch.fx.Node | None = None) -> torch.fx.Node:
        if x is not None and type(x) is not torch.fx.Node:
            raise TypeError("x must be of type torch.fx.Node.")
        if self.src is not None:
            x = self._ResolveRef(graph=graph, ref=self.src)
        if x is None:
            raise TypeError("x must be of type torch.fx.Node.")
        sel = fs_selector.GenerateInstance(indices=indices, selector=self.selector)
        out = self._Lower(graph=graph, indices=indices, x=x)
        if not isinstance(out.type, tuple) or not out.type:
            raise RuntimeError(f"{type(self).__name__}._Lower returned a node without a selector tuple.")
        if sel not in out.type:
            out.type = (*out.type, sel)
        return out

    def _Lower(self, *, graph: torch.fx.Graph, indices: tuple[int, ...], x: torch.fx.Node) -> torch.fx.Node:
        raise NotImplementedError
