import numpy as np
from source_typography import source_typography


def test_opencv5_hough_lines_shape_is_supported(tmp_path):
    from PIL import Image
    reference = np.full((60, 80, 3), 255, np.uint8)
    cleaned = reference.copy()
    reference[20:40, 20:44] = 40
    result = source_typography(reference, cleaned, {'x': 20, 'y': 20, 'width': 24, 'height': 20}, 'dialogue')
    assert result['font_variant'] in {'regular', 'bold', 'italic', 'bold_italic'}
    assert result['raw_bold_score'] >= 0


def test_empty_page_does_not_crash(tmp_path):
    from PIL import Image
    reference = np.full((20, 20, 3), 255, np.uint8)
    cleaned = reference.copy()
    result = source_typography(reference, cleaned, {'x': 0, 'y': 0, 'width': 20, 'height': 20}, 'dialogue')
    assert result['raw_italic_score'] == 0.0
