from pathlib import Path

import cv2
import numpy as np

from core.unicode_image_io import read_image, write_image


def test_unicode_path_round_trip(tmp_path: Path) -> None:
    output_path = tmp_path / "랩실" / "표본 프레임" / "frame_0000.jpg"
    image = np.zeros((48, 64, 3), dtype=np.uint8)
    image[8:40, 12:52] = (25, 150, 240)

    assert write_image(
        output_path,
        image,
        [int(cv2.IMWRITE_JPEG_QUALITY), 95],
    )
    loaded = read_image(output_path)

    assert loaded is not None
    assert loaded.shape == image.shape
    assert output_path.is_file()
    assert output_path.stat().st_size > 0


def test_write_image_rejects_missing_suffix(tmp_path: Path) -> None:
    image = np.zeros((8, 8, 3), dtype=np.uint8)
    assert not write_image(tmp_path / "확장자없음", image)
