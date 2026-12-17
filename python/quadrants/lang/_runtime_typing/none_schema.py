"""Represent an absent kernel argument independently of template annotations."""


class NoneSchema:
    """Describe an absent argument, which consumes no runtime argument slots."""

    __slots__ = ()


NONE_SCHEMA = NoneSchema()
