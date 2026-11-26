"""Place-recognition methods; importing this package registers them."""
import importlib
import warnings

from . import dummy, group1, native_triangle, ours, ours_mono, scan_context, visual  # noqa: F401

# Methods that need the GPU extra or external code. A module that is absent or fails to import
# must not remove the other methods from the registry.
for _name in ('ours_gpu', 'ours_cpu', 'ours_vote', 'bevplace', 'ours_cam', 'ours_two_stage', 'ours_engine',
              'segmatch'):
    try:
        importlib.import_module(f'{__name__}.{_name}')
    except ModuleNotFoundError as e:
        if e.name != f'{__name__}.{_name}':
            warnings.warn(f'method module {_name} not registered: {e!r}')
    except Exception as e:  # noqa: BLE001
        warnings.warn(f'method module {_name} not registered: {e!r}')
