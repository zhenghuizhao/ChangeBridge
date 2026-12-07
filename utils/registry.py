"""Named registries for dataset and runner constructors."""
import logging
from typing import Optional


class Register:
    # Register
    def __init__(self, registry_name: str):
        # Register initialization
        self.dict = {}
        self._name = registry_name

    def __setitem__(self, key, value):
        # Named entry registration
        if not callable(value):
            raise TypeError(
                f"Registry '{self._name}' only accepts callables, got {type(value).__name__}"
            )
        if key is None:
            key = value.__name__
        if key in self.dict:
            logging.warning("Key %s already in registry %s.", key, self._name)
        self.dict[key] = value

    def register(self, name: Optional[str] = None):
        # Register
        def decorator(target):
            # Decorator
            key = name if name is not None else None
            self[key] = target
            return target
        return decorator

    def register_with_name(self, name):
        # Register with name
        return self.register(name)

    def __getitem__(self, key):
        # Item lookup
        try:
            return self.dict[key]
        except KeyError:
            avail = ", ".join(sorted(self.dict.keys())) or "[empty]"
            raise KeyError(
                f"Key '{key}' not found in registry '{self._name}'. "
                f"Available: {avail}"
            )

    def get(self, key, default=None):
        # Get
        return self.dict.get(key, default)

    def __contains__(self, key):
        # Registry membership
        return key in self.dict

    def keys(self):
        # Registered names
        return self.dict.keys()

    def items(self):
        # Registered names and components
        return self.dict.items()

    def __repr__(self):
        # Registry representation
        return f"Register(name={self._name}, keys={list(self.dict.keys())})"


class Registers:
    # Shared project registries
    def __init__(self):
        # Registers initialization
        raise RuntimeError("Registers is not intended to be instantiated")

    datasets = Register('datasets')
    runners = Register('runners')
