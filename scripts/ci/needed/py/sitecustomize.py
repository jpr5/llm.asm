"""Under reads.py: an import asks for the names it wants instead of listing the folder they are in, so that a job depends on
those and not on every new file beside them."""
from importlib import _bootstrap_external as _b


class _All:
    def __contains__(self, name):
        return True


def _fill_cache(self):
    self._path_cache = self._relaxed_path_cache = _All()


_b.FileFinder._fill_cache = _fill_cache
