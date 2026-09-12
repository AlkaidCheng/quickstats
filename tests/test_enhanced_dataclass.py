"""Tests for enhanced_dataclass under inheritance."""
from enum import Enum

import pytest

from quickstats.core import decorators
from quickstats.core.decorators import enhanced_dataclass
from quickstats.core.type_validation import ValidationError


class Kind(Enum):
    A = 'a'
    B = 'b'


@enhanced_dataclass(kw_only=True, slots=True, validate_on_set=False)
class Base:
    value: int = 0

    def __post_init__(self) -> None:
        self.value += 1


@enhanced_dataclass(kw_only=True, slots=True, validate_on_set=False)
class Derived(Base):
    kind: Kind = Kind.A

    def __post_init__(self) -> None:
        super().__post_init__()
        if isinstance(self.kind, str):
            self.kind = Kind(self.kind)


@enhanced_dataclass(kw_only=True, slots=True, validate_on_set=False)
class Inheriting(Base):
    extra: int = 0


class Plain(Base):
    pass


class TestInheritance:
    """A subclass extends __post_init__ the standard way: super() works
    under slots, the base hook does the base's work only, and the fields
    are checked once, after the subclass has finished. The classes check
    on init only, so a string a hook turns into its enum member passes."""

    def test_super_works_in_a_slots_subclass(self):
        assert Derived().value == 1

    def test_a_subclass_normalizes_after_the_base_hook(self):
        assert Derived(kind='b').kind is Kind.B
        with pytest.raises(ValidationError, match="field 'kind'"):
            Derived(kind=3)

    @pytest.mark.parametrize('cls, checks', [(Derived, 2), (Inheriting, 2), (Plain, 1)],
                             ids=['own-hook', 'inherited-hook', 'plain-subclass'])
    def test_the_fields_are_checked_once(self, cls, checks, monkeypatch):
        calls = []
        real = decorators.check_type
        monkeypatch.setattr(decorators, 'check_type',
                            lambda value, typ, **kw: calls.append(value) or real(value, typ, **kw))
        cls()
        assert len(calls) == checks
