"""Every script an analysis of the registry runs is shipped in the analysis notebook
(figure-448 failed on 2026-12-30 because analysis/probe_figure.py was not)."""
import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def test_every_registered_script_is_in_the_analysis_files():
    reg = json.loads((REPO / 'analysis/registry.json').read_text())
    reg = reg.get('analyses', reg)
    need = {c for v in reg.values() for c in v['command'] if str(c).startswith('analysis/')}
    src = (REPO / 'tools/build_notebook.py').read_text()
    files = set(re.findall(r"'(analysis/[^']+)'", src.split('ANALYSIS_FILES', 1)[1].split(']', 1)[0]))
    assert need <= files, sorted(need - files)
