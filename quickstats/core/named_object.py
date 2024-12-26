from typing import List, Set, Optional
import uuid

from .abstract_object import AbstractObject

class NamedObject(AbstractObject):
    """
    Represents an object with an optional name and a set of tags.

    Attributes
    ----------
    name : str
        The name of the object. If not provided, a unique name will be generated.
    tags : Set[str]
        A set of tags associated with the object.
    """

    def __init__(
        self,
        name: Optional[str] = None,
        tags: Optional[List[str]] = None,
        verbosity: str = 'INFO',
        **kwargs
    ):
        """
        Initializes a NamedObject with optional name, tags, and verbosity.

        Parameters
        ----------
        name : Optional[str], default=None
            The name of the object. If None, a unique name will be assigned.
        tags : Optional[List[str]], default=None
            A list of tags for the object. If None, an empty set is used.
        verbosity : str, default='INFO'
            The verbosity level for logging or diagnostics.
        **kwargs : dict
            Additional keyword arguments for the parent class.
        """
        super().__init__(verbosity=verbosity, **kwargs)
        self.name = name
        self.tags = tags

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(name={self.name!r})"

    @property
    def name(self) -> str:
        """
        The name of the object.

        Returns
        -------
        str
            The name of the object.
        """
        return self._name

    @name.setter
    def name(self, value: Optional[str]) -> None:
        """
        Sets the name of the object.

        Parameters
        ----------
        value : Optional[str]
            The name to set. If None, a unique name will be assigned.

        Raises
        ------
        TypeError
            If the value is not a string.
        ValueError
            If the value is an empty string.
        """
        if value is None:
            self._name = self._generate_name()
        elif not isinstance(value, str):
            raise TypeError("`name` must be a string")
        elif not value.strip():
            raise ValueError("`name` cannot be empty")
        else:
            self._name = value.strip()

    @property
    def tags(self) -> Set[str]:
        """
        The tags associated with the object.

        Returns
        -------
        Set[str]
            A set of tags.
        """
        return self._tags

    @tags.setter
    def tags(self, values: Optional[List[str]]) -> None:
        """
        Sets the tags for the object.

        Parameters
        ----------
        values : Optional[List[str]]
            A list of tags to set. If None, an empty set is used.

        Raises
        ------
        TypeError
            If any value in the list is not a string.
        """
        if values is None:
            self._tags = set()
        elif not all(isinstance(value, str) for value in values):
            raise TypeError("Every tag must be a string")
        else:
            self._tags = {value.strip() for value in values if value.strip()}

    def _generate_name(self) -> str:
        """
        Generates a unique name for the object.

        Returns
        -------
        str
            A unique name.
        """
        return uuid.uuid4().hex
