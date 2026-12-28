"""The size sweep (analysis/size_sweep.py) changes only the image size and the batch of the trained configurations."""
import os
import sys
from pathlib import Path

import pytest

pytest.importorskip('torch')
REPO = Path(__file__).resolve().parents[1]
os.environ.setdefault('IPS_PRETRAINED', '0')
os.environ.setdefault('IPS_WORK', str(Path(os.environ.get('TMPDIR', '/tmp')) / 'ips-test-work'))
sys.path[:0] = [str(REPO / 'src'), str(REPO / 'analysis')]

from ips_suite.config.experiments import REGISTRY                     # noqa: E402
from size_sweep import MODELS, conf_at                                # noqa: E402

ALLOWED = {'full': {'img_size', 'baseline_size'}, 'ips66': {'img_size'}, 'c16': {'img_size', 'idx_warmup_epochs'},
           'c16t': {'img_size', 'idx_warmup_epochs'}, 'ips66_lazy': {'img_size', 'loading'},
           'c16t_lazy': {'img_size', 'idx_warmup_epochs', 'loading'}}


@pytest.mark.parametrize('model', MODELS)
def test_only_the_size_and_the_batch_change(model):
    ref = REGISTRY[MODELS[model]][0]
    c = vars(conf_at(model, 1344, 1))
    changed = {k for k in c.keys() | ref.keys() if c.get(k) != ref.get(k)}
    assert changed <= ALLOWED[model] | {'B', 'B_seq'}
    assert c['img_size'] == 1344 and c['B'] == 1 and c.get('baseline_size', 1344) == 1344
