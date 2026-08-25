"""Streaming video access."""

from __future__ import annotations

import numpy as np
import pytest

from semantic_kinematics.core.video import VideoSource
from tests.synthetic import make_blob_video, uniform_translation


@pytest.fixture(scope="module")
def small_video(tmp_path_factory) -> str:
    path = tmp_path_factory.mktemp("video") / "blobs.avi"
    initial = np.array([[50.0, 60.0], [200.0, 100.0]])
    make_blob_video(path, uniform_translation(initial, (5.0, 0.0)),
                    n_frames=12, fps=10.0)
    return str(path)


def test_iteration_and_metadata(small_video: str) -> None:
    with VideoSource(small_video) as video:
        assert video.n_frames == 12
        assert video.fps == pytest.approx(10.0)
        frames = list(video)
        assert [i for i, _ in frames] == list(range(12))
        assert frames[0][1].shape == (240, 320, 3)
        assert frames[0][1].dtype == np.uint8


def test_random_access_matches_iteration(small_video: str) -> None:
    with VideoSource(small_video) as video:
        via_iter = dict(iter(video))
        assert np.array_equal(video.read(5), via_iter[5])


def test_pairs_rolls_two_frames(small_video: str) -> None:
    with VideoSource(small_video) as video:
        pairs = list(video.pairs())
        assert len(pairs) == 11
        index, first, second = pairs[0]
        assert index == 0
        assert not np.array_equal(first, second)


def test_frame_range(small_video: str) -> None:
    with VideoSource(small_video, frame_range=(3, 8)) as video:
        assert video.n_frames == 5
        indices = [i for i, _ in video]
        assert indices == [3, 4, 5, 6, 7]
    with pytest.raises(ValueError, match="out of bounds"):
        VideoSource(small_video, frame_range=(0, 99))


def test_fingerprint_stable_and_range_sensitive(small_video: str) -> None:
    with VideoSource(small_video) as a, VideoSource(small_video) as b:
        assert a.fingerprint == b.fingerprint
    with VideoSource(small_video, frame_range=(1, 5)) as c:
        assert c.fingerprint != a.fingerprint


def test_missing_file() -> None:
    with pytest.raises(FileNotFoundError):
        VideoSource("no_such_file.avi")
