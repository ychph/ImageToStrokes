"""Content hierarchy. Layer names and drawing steps are optional references only."""

import json
from pathlib import Path
from typing import Annotated

from layers import Stack
from pydantic import BaseModel, ConfigDict, Field

Key = Annotated[str, Field(min_length=1, max_length=64)]
Label = Annotated[str, Field(min_length=1, max_length=180)]


class Node(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)
    id: Key
    name: Label
    parent: Key | None = None
    layers: list[Label] = Field(default_factory=list, max_length=256)
    steps: list[int] = Field(default_factory=list, max_length=512)
    box: tuple[int, int, int, int] | None = None
    note: str = Field(default="", max_length=400)


class Scene(BaseModel):
    model_config = ConfigDict(extra="forbid")
    revision: str = "initial"
    nodes: list[Node] = Field(default_factory=list, max_length=2048)

    def check(self, root: Path):
        index = {n.id: n for n in self.nodes}
        if len(index) != len(self.nodes):
            raise ValueError("内容节点 ID 重复")
        plan = json.loads((root / "plan.json").read_bytes())
        layers = {x.name for x in Stack.read(root).layers}
        for n in self.nodes:
            path = set()
            p = n
            while p is not None:
                if p.id in path:
                    raise ValueError("内容树不能有环")
                path.add(p.id)
                if len(path) > 64:
                    raise ValueError("内容树最多 64 级")
                if p.parent is None:
                    break
                if p.parent not in index:
                    raise ValueError("父节点不存在，请一并移动或删除子节点")
                p = index[p.parent]
            if not set(n.layers) <= layers:
                raise ValueError("关联图层不存在")
            if any(not 1 <= s <= len(plan["tasks"]) for s in n.steps):
                raise ValueError("关联工序不存在")
            if n.box:
                x, y, r, b = n.box
                if not (0 <= x < r <= plan["width"] and 0 <= y < b <= plan["height"]):
                    raise ValueError("构图框越界或为空")
        return self
