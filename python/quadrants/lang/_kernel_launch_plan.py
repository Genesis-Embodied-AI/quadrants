"""Record native argument destinations independently of compilation and launch traversal order."""

from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True)
class ArgumentLaunchPlan:
    """Describe a runtime leaf or a container whose children supply native arguments.

    These records belong to one compiled specialization, not to a shared schema or a Python argument instance.
    Compilation fills the slots and members; launch only reads them.
    """

    annotation: Any = None
    slot: int | None = None
    members: list[tuple[str, "ArgumentLaunchPlan"]] = field(default_factory=list)

    def get_member(self, name: str) -> "ArgumentLaunchPlan":
        """Get or create a member record during compilation, sharing its parent with other members."""
        for member_name, argument_launch_plan in self.members:
            if member_name == name:
                return argument_launch_plan

        argument_launch_plan = ArgumentLaunchPlan()
        self.members.append((name, argument_launch_plan))
        return argument_launch_plan

    def prune_unused_members(self) -> bool:
        """Only retain members with a native argument slot or descendants with one, and discard the rest.

        Return whether this plan has a native argument slot or any retained members.
        """
        self.members[:] = [
            (name, argument_launch_plan)
            for name, argument_launch_plan in self.members
            if argument_launch_plan.prune_unused_members()
        ]
        return self.slot is not None or bool(self.members)


KernelLaunchPlan = tuple[tuple[int, ArgumentLaunchPlan], ...]


def create_kernel_launch_plan(
    argument_launch_plans: list[ArgumentLaunchPlan],
) -> KernelLaunchPlan:
    """Keep runtime roots with their Python argument indices after native parameter declaration is complete."""
    return tuple(
        (index, argument_launch_plan)
        for index, argument_launch_plan in enumerate(argument_launch_plans)
        if argument_launch_plan.prune_unused_members()
    )
