"""Record native argument destinations independently of compilation and launch traversal order."""

from dataclasses import dataclass, field
from typing import Any, ClassVar, Literal


@dataclass(frozen=True, slots=True)
class ArgumentSlot:
    """Describe one runtime value and its allocated native argument slot."""

    annotation: Any
    slot: int
    is_container: ClassVar[Literal[False]] = False


@dataclass(slots=True)
class ContainerLaunchPlan:
    """Describe named child plans for one container, with no native slot of its own.

    Compilation builds this tree for one specialization. Launch reads it without changing its structure.
    """

    annotation: Any = None
    members: list[tuple[str, "ArgumentLaunchPlan"]] = field(default_factory=list)
    is_container: ClassVar[Literal[True]] = True

    def get_container_member(self, name: str) -> "ContainerLaunchPlan":
        """Get or create a child container plan during compilation."""
        for member_name, member_plan in self.members:
            if member_name == name:
                assert member_plan.is_container is True
                return member_plan

        member_plan = ContainerLaunchPlan()
        self.members.append((name, member_plan))
        return member_plan

    def prune_unused_members(self) -> bool:
        """Only retain argument slots and containers containing argument slots, and discard the rest.

        Return whether any members are retained.
        """
        self.members[:] = [
            (name, member_plan)
            for name, member_plan in self.members
            if member_plan.is_container is False or member_plan.prune_unused_members()
        ]
        return bool(self.members)


ArgumentLaunchPlan = ArgumentSlot | ContainerLaunchPlan
KernelLaunchPlan = tuple[tuple[int, ArgumentLaunchPlan], ...]


def create_kernel_launch_plan(argument_launch_plans: list[ArgumentLaunchPlan | None]) -> KernelLaunchPlan:
    """Keep runtime roots with their Python argument indices after native parameter declaration is complete."""
    return tuple(
        (index, argument_launch_plan)
        for index, argument_launch_plan in enumerate(argument_launch_plans)
        if argument_launch_plan is not None
        and (argument_launch_plan.is_container is False or argument_launch_plan.prune_unused_members())
    )
