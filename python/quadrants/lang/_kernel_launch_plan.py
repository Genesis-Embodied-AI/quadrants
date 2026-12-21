"""Record native argument destinations independently of compilation and launch traversal order."""

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True, slots=True)
class LeafLaunchPlan:
    """Describe one runtime value and its allocated native argument slot."""

    annotation: Any
    slot: int


@dataclass(slots=True)
class ContainerLaunchPlan:
    """Describe named child plans for one container, with no native slot of its own.

    Compilation builds this tree for one specialization. Launch reads it without changing its structure.
    """

    annotation: Any = None
    members: list[tuple[str, "ArgumentLaunchPlan"]] = field(default_factory=list)

    def get_container_member(self, name: str) -> "ContainerLaunchPlan":
        """Get or create a child container plan during compilation."""
        for member_name, member_plan in self.members:
            if member_name == name:
                assert isinstance(member_plan, ContainerLaunchPlan)
                return member_plan

        member_plan = ContainerLaunchPlan()
        self.members.append((name, member_plan))
        return member_plan

    def remove_empty_containers(self) -> bool:
        """Remove empty container members, and return whether any members remain."""
        self.members[:] = [
            (name, member_plan)
            for name, member_plan in self.members
            if isinstance(member_plan, LeafLaunchPlan) or member_plan.remove_empty_containers()
        ]
        return bool(self.members)


ArgumentLaunchPlan = LeafLaunchPlan | ContainerLaunchPlan
KernelLaunchPlan = tuple[tuple[int, ArgumentLaunchPlan], ...]


def create_kernel_launch_plan(argument_launch_plans: list[ArgumentLaunchPlan | None]) -> KernelLaunchPlan:
    """Take the list of plans built during compilation and produce the plan used at launch.

    It:

    - Removes empty containers.
    - Skips entries with no plan.
    - Pairs each remaining plan with its original Python argument index.

    For example, if the container has retained members:

    ```python
    [LeafLaunchPlan(...), None, ContainerLaunchPlan(...)]
    ```

    becomes:

    ```python
    ((0, LeafLaunchPlan(...)), (2, ContainerLaunchPlan(...)))
    ```

    At launch, those indices select `py_args[0]` and `py_args[2]`. The slots inside each plan identify where their values
    go in the native argument buffer.
    """
    return tuple(
        (index, argument_launch_plan)
        for index, argument_launch_plan in enumerate(argument_launch_plans)
        if argument_launch_plan is not None
        and (isinstance(argument_launch_plan, LeafLaunchPlan) or argument_launch_plan.remove_empty_containers())
    )
