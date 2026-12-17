"""Regression tests for RTMPose-X pipeline resume fingerprints."""
import copy
import json
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def trainer(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'RTMPose-X'))
    import train
    return train


def test_pipeline_ignores_only_demo_sources(trainer, tmp_path, monkeypatch):
    monkeypatch.setattr(trainer, 'ROOT', tmp_path)
    for name in ('app.py', 'pipeline.py', 'usage_stats.py', 'train.py', 'models.py'):
        (tmp_path / name).write_text('original')
    (tmp_path / 'annotations').mkdir()
    for name in ('annotations/person_keypoints_train2017.json', 'annotations/person_keypoints_val2017.json',
                 'image_index.json', 'mpii_image_index.json', 'val_records.npz', 'base.pth'):
        (tmp_path / name).touch()
    for name in ('train_records.npz', 'mpii_train_records.npz'):
        np.savez(tmp_path / name, image_ids=[1])
    output = tmp_path / 'run'

    def check():
        # No stages are needed to exercise creation and validation of pipeline.json.
        trainer.run_pipeline([], tmp_path / 'base.pth', tmp_path, output, 1, not output.exists())

    check()
    manifest = output / 'pipeline.json'
    original = manifest.read_bytes()
    assert set(json.loads(original)['specification']['sources']) == {'models.py', 'train.py'}
    (tmp_path / 'app.py').write_text('new layout')
    (tmp_path / 'pipeline.py').write_text('reuse local weights')
    (tmp_path / 'usage_stats.py').unlink()
    check()
    assert manifest.read_bytes() == original
    (tmp_path / 'models.py').write_text('different model')
    with pytest.raises(ValueError, match='fingerprints changed'):
        check()
    assert manifest.read_bytes() == original


@pytest.fixture
def legacy_specs(trainer):
    pair = json.loads((trainer.ROOT / 'configs' / 'resume_compatibility.json').read_text())
    current = dict(plans=[{'batch_size': 4}], gpus=1, base_sha256='base', data={'train': 'data'},
                   sources={'train.py': pair['after'], 'models.py': 'model'})
    saved = copy.deepcopy(current)
    saved['sources'].update({'train.py': pair['before'][0], 'app.py': 'old UI',
                             'pipeline.py': 'old inference', 'usage_stats.py': 'stats'})
    return saved, current


def test_legacy_resume_keeps_original_record(trainer, legacy_specs):
    saved, current = legacy_specs
    versions = json.loads((trainer.ROOT / 'configs' / 'resume_compatibility.json').read_text())
    for version in versions['before']:
        saved['sources']['train.py'] = version
        original = copy.deepcopy(saved)
        assert trainer._resume_matches(saved, current)
        assert saved == original
    saved['sources']['train.py'] = 'unrecognized trainer'
    assert not trainer._resume_matches(saved, current)


@pytest.mark.parametrize('field', ['plans', 'gpus', 'base_sha256', 'data', 'train.py', 'models.py', 'new.py'])
def test_legacy_resume_rejects_other_changes(trainer, legacy_specs, field):
    saved, current = legacy_specs
    if field.endswith('.py'):
        current['sources'][field] = 'changed'
    else:
        current[field] = 'changed'
    assert not trainer._resume_matches(saved, current)
