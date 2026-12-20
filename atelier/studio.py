"""Stage-by-stage workspace for trusted local Python paintings."""

from typing import Annotated, Literal, Self

from paper import Paper
from pydantic import BaseModel, ConfigDict, Field, model_validator

Name = Annotated[str, Field(min_length=1, max_length=180)]
Point = tuple[float, float]


class Record(BaseModel):
    model_config = ConfigDict(
        extra="forbid", str_strip_whitespace=True, allow_inf_nan=False
    )


class Subject(Record):
    name: Name
    role: Name
    box: tuple[int, int, int, int]


class Task(Record):
    phase: Name
    subject: Name
    action: Name
    check: Name
    layer: Name | None = None


class Plan(Record):
    origin: Literal["recorded", "inferred"] = "recorded"
    paper: Paper = "classic"
    title: Name
    intention: Name
    reserve: Name
    width: int = Field(ge=64, le=4096)
    height: int = Field(ge=64, le=4096)
    seed: int = Field(default=1, ge=0)
    subjects: list[Subject] = Field(min_length=1)
    tasks: list[Task] = Field(min_length=1)

    @model_validator(mode="after")
    def coherent(self) -> Self:
        names = {s.name for s in self.subjects}
        if len(names) != len(self.subjects) or names != {t.subject for t in self.tasks}:
            raise ValueError(
                "对象名须唯一，每个对象至少安排一道工序，工序不得引用未登记对象"
            )
        for s in self.subjects:
            x, y, r, b = s.box
            if not (0 <= x < r <= self.width and 0 <= y < b <= self.height):
                raise ValueError(f"{s.name} 的构图框无效或越界")
        phases = [t.phase for t in self.tasks]
        groups = [p for i, p in enumerate(phases) if i == 0 or phases[i - 1] != p]
        if len(groups) != len(set(groups)) or "草稿" in groups[1:]:
            raise ValueError("同阶段工序需连续，草稿只能放在开头")
        return self
