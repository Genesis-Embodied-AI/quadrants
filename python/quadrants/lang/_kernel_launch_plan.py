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
        for member_name, binding in self.members:
            if member_name == name:
                return binding

        binding = ArgumentLaunchPlan()
        self.members.append((name, binding))
        return binding

    def prune_unused_members(self) -> bool:
        """Remove compile-time-only children and return whether this binding supplies any native arguments."""
        self.members[:] = [(name, binding) for name, binding in self.members if binding.prune_unused_members()]
        return self.slot is not None or bool(self.members)


KernelLaunchPlan = tuple[tuple[int, ArgumentLaunchPlan], ...]


def create_kernel_launch_plan(
    argument_bindings: list[ArgumentLaunchPlan],
) -> KernelLaunchPlan:
    """Keep runtime roots with their Python argument indices after native parameter declaration is complete."""
    return tuple((index, binding) for index, binding in enumerate(argument_bindings) if binding.prune_unused_members())
