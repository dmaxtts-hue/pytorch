"""ramjet builds your worktree on Modal and runs a command or tests there. It loads its
recipe module through FromSource: recipe.DIGEST names a lineage of build images by the
bytes of recipe.py, so they must be the code that runs."""

import importlib.abc
import importlib.machinery
import importlib.util
import sys
from collections.abc import Sequence
from pathlib import Path
from types import ModuleType


class FromSource(importlib.machinery.SourceFileLoader):
    """Runs a module's file as read once and gives it those bytes as SOURCE. Never from
    bytecode: Python keeps that through an edit which leaves the file's size and time as
    they were."""

    def exec_module(self, module: ModuleType) -> None:
        source = vars(module)["SOURCE"] = self.get_data(self.path)
        exec(self.source_to_code(source, self.path), vars(module))


class _RecipeFinder(importlib.abc.MetaPathFinder):
    def find_spec(
        self, name: str, path: Sequence[str] | None, target: ModuleType | None = None
    ) -> importlib.machinery.ModuleSpec | None:
        if name != f"{__name__}.recipe":
            return None
        file = str(Path(__file__).with_name("recipe.py"))
        loader = FromSource(name, file)
        return importlib.util.spec_from_file_location(name, file, loader=loader)


sys.meta_path.insert(0, _RecipeFinder())
