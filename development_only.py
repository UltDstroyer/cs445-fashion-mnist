"""Block official Fashion-MNIST test-file access during development evaluation."""

import os
import sys
from contextlib import contextmanager

_scopes = []
_installed = False
_file_events = {'open', 'os.remove', 'os.rename', 'os.chmod', 'os.utime',
                'os.link', 'os.symlink', 'shutil.copyfile', 'shutil.copystat', 'shutil.copymode'}


def official_test_path(value):
    if not isinstance(value, (str, bytes, os.PathLike)):
        return False
    path = os.fsdecode(value).replace('\\', '/').lower()
    name = path.rsplit('/', 1)[-1].removesuffix('.gz')
    return (name in {'t10k-images-idx3-ubyte', 't10k-labels-idx1-ubyte',
                     'test-images-idx3-ubyte', 'test-labels-idx1-ubyte'}
            or path.endswith('fashionmnist/processed/test.pt'))


def _audit(event, args):
    if _scopes and event in _file_events and any(official_test_path(arg) for arg in args):
        for scope in _scopes:
            scope['blocked_official_test_accesses'] += 1
        raise PermissionError('Official Fashion-MNIST test files are reserved; development access is blocked')


@contextmanager
def development_only():
    """An audit hook rejects reserved-file I/O before the operating system opens it.

    Scopes can be nested. Synthetic arrays are allowed; official test filenames
    cannot be opened, written, renamed or removed while a scope is active.
    """
    global _installed
    if not _installed:
        sys.addaudithook(_audit)
        _installed = True
    state = {'blocked_official_test_accesses': 0}
    _scopes.append(state)
    try:
        yield state
    finally:
        assert _scopes.pop() is state
