from typing import Any, Dict, List, Optional
from quickstats.core.typing import NOTSET

class TreeData:
    """
    A tree-like data structure with hierarchical key-value storage, 
    supporting nested namespaces and flexible key lookups.
    """

    def __init__(self, data: Optional[Dict[str, Any]] = None, delimiter: str = '.'):
        self._delimiter = delimiter
        self.load(data)

    @classmethod
    def create(cls, data: Optional[Dict[str, Any]] = None, delimiter: str = '.'):
        """
        Factory method for creating a TreeData instance.
        """
        return cls(data, delimiter=delimiter)

    def load(self, data: Optional[Dict[str, Any]] = None) -> None:
        """
        Load a dictionary into the tree structure, resetting existing data.
        """
        self._branches: Dict[str, Any] = {}
        if data:
            for key, value in data.items():
                self.set(key, value)

    def __setitem__(self, key: str, value: Any) -> None:
        """
        Set a value in the tree structure.
        """
        self.set(key, value)

    def __getitem__(self, key: str) -> Any:
        """
        Get a value from the tree structure.
        """
        value = self.get(key)
        if value is NOTSET:
            raise KeyError(f'{key} not found in tree')
        return value

    def __getattr__(self, key: str) -> Any:
        """
        Get a branch or value as an attribute.
        """
        return self._branches[key]

    def __contains__(self, key: str) -> bool:
        """
        Check if a key exists in the tree.
        """
        return self.get(key) is not NOTSET

    def _branch_split(self, key: str, maxsplit: int = -1):
        """
        Split the key based on the delimiter.
        """
        return key.split(self._delimiter, maxsplit)

    def get(self, key: str, value: Any = NOTSET) -> Any:
        """
        Retrieve a value from the tree, navigating nested branches.

        Parameters
        ----------
        key : str
            The key to look up, potentially containing delimiters for nested access.
        value : any
            The value to return if the key is not found (default is NOTSET).

        Returns
        -------
        any
            The value found in the tree, or `value` if not found.
        """
        current = self
        for branch in self._branch_split(key):
            if not isinstance(current, TreeData):
                return value
            current = current._branches.get(branch, value)
        return current

    def set(self, key: str, value: Any) -> None:
        """
        Set a value in the tree, creating nested branches as needed.

        Parameters
        ----------
        key : str
            The key to set, potentially containing delimiters for nested access.
        value : any
            The value to assign at the given key.
        """
        if self._delimiter not in key:
            self._branches[key] = value
        else:
            branch, subbranch = self._branch_split(key, 1)
            if branch not in self._branches:
                self._branches[branch] = self.create(delimiter=self._delimiter)
            self._branches[branch][subbranch] = value

    def branches(self) -> List[str]:
        """
        Return the list of top-level branches in the tree.

        Returns
        -------
        list of str
            A list of keys representing the top-level branches.
        """
        return [key for key in self._branches if isinstance(self._branches[key], TreeData)]

    def todict(self, nested: bool = False) -> Dict[str, Any]:
        """
        Convert the TreeData object to a dictionary.

        Parameters
        ----------
        nested : bool
            If True, return a nested dictionary. If False, return a flat dictionary with delimiter-separated keys.

        Returns
        -------
        dict
            The dictionary representation of the tree.
        """
        result = {}
        for key, value in self._branches.items():
            if isinstance(value, TreeData):
                if nested:
                    result[key] = value.todict(nested=True)
                else:
                    sub_dict = value.todict(nested=False)
                    for subkey, subvalue in sub_dict.items():
                        result[f"{key}{self._delimiter}{subkey}"] = subvalue
            else:
                result[key] = value
        return result

    def __repr__(self) -> str:
        """
        String representation of the TreeData object, showing its structure.
        """
        class_name = self.__class__.__name__
        return f"<{class_name}: {self._branches}>"
