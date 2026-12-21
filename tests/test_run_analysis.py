"""Tests of analysis/run_analysis.py: DDR is found wherever it is mounted."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'analysis'))
import run_analysis as R                        # noqa: E402


def test_ddr_is_found_at_any_depth_or_reported_missing(tmp_path, capsys):
    for where in ('a/DDR-dataset', 'b/datasets/owner/name/DDR-dataset'):
        root = tmp_path / where.split('/')[0]
        home = tmp_path / where
        (home / 'DR_grading').mkdir(parents=True)
        (home / 'DR_grading' / 'train.txt').write_text('')
        assert R.find_ddr(root) == home
    empty = tmp_path / 'c'
    (empty / 'other').mkdir(parents=True)
    assert R.find_ddr(empty) is None and 'other' in capsys.readouterr().out
