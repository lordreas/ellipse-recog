"""Tables of the final design with F (scripts/final_f/ff_table.py): a re-run file that does not belong to the row
stops the table (docs/proof/design_changes_review.md finding 1)."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts' / 'final_f'))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts' / 'lidar_benchmarks'))
import ff_table as T  # noqa: E402


def test_rerun_must_cover_every_answer_with_the_stored_count():
    T.check_rerun(dict(answered=5, rerun=5, s_equal=5, g_equal=5), 'x')
    for bad in (dict(rerun=4), dict(s_equal=0), dict(g_equal=4)):        # missing file part; other row's counts
        with pytest.raises(ValueError):
            T.check_rerun(dict(dict(answered=5, rerun=5, s_equal=5, g_equal=5), **bad), 'x')
