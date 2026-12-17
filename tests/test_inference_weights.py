"""Offline checks for the shared demo and CLI weight lookup."""
from pathlib import Path
from unittest.mock import Mock

import pytest


@pytest.fixture
def pipeline_module(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'RTMPose-X'))
    import pipeline
    monkeypatch.delenv('RSN_POSE_WEIGHTS', raising=False)
    monkeypatch.delenv('RSN_DETECTOR_WEIGHTS', raising=False)
    monkeypatch.setattr(pipeline, 'LOCAL_POSE_WEIGHTS', tmp_path / pipeline.MODEL_FILE)
    monkeypatch.setattr(pipeline, 'download_pose', Mock(return_value=tmp_path / 'hub.pth'))
    monkeypatch.setattr(pipeline, 'download_detector', Mock(return_value=tmp_path / 'cached.onnx'))
    return pipeline


def test_local_checkpoint_reused_without_hub(pipeline_module, monkeypatch, tmp_path):
    p = pipeline_module
    p.LOCAL_POSE_WEIGHTS.touch()
    monkeypatch.chdir(tmp_path.parent)
    assert p.resolve_pose_weights() == p.LOCAL_POSE_WEIGHTS
    p.download_pose.assert_not_called()


def test_missing_weights_use_download_helpers(pipeline_module, tmp_path):
    p = pipeline_module
    assert p.resolve_pose_weights() == tmp_path / 'hub.pth'
    assert p.resolve_detector_weights() == tmp_path / 'cached.onnx'
    p.download_pose.assert_called_once_with()
    p.download_detector.assert_called_once_with()


def test_explicit_weights_override_environment_and_defaults(pipeline_module, monkeypatch):
    p = pipeline_module
    p.LOCAL_POSE_WEIGHTS.touch()
    monkeypatch.setenv('RSN_POSE_WEIGHTS', 'env.pth')
    monkeypatch.setenv('RSN_DETECTOR_WEIGHTS', 'env.onnx')
    assert p.resolve_pose_weights() == Path('env.pth')
    assert p.resolve_detector_weights() == Path('env.onnx')
    assert p.resolve_pose_weights('custom.pth') == Path('custom.pth')
    assert p.resolve_detector_weights('custom.onnx') == Path('custom.onnx')
    p.download_pose.assert_not_called()
    p.download_detector.assert_not_called()
