import cv2
import numpy as np


def _has_standard_rgb_marker(data):
    """Find RoboTwin's XPL-RGB1 JPEG comment before the image scan."""
    if bytes(data[:2]) != b"\xff\xd8":
        return False

    offset = 2
    while offset + 3 < len(data) and data[offset] == 0xFF:
        marker = data[offset + 1]
        if marker == 0xFF:
            offset += 1
            continue
        if marker in (0xDA, 0xD9):
            break
        size = (int(data[offset + 2]) << 8) | int(data[offset + 3])
        end = offset + 2 + size
        if size < 2 or end > len(data):
            break
        if marker == 0xFE and size == 10 and bytes(data[offset + 4:end]) == b"XPL-RGB1":
            return True
        offset = end
    return False


def decode_robotwin_rgb(buffer):
    """Decode legacy RoboTwin JPEGs and marked standard RGB JPEGs."""
    data = np.frombuffer(buffer, dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is not None and _has_standard_rgb_marker(data):
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return image
