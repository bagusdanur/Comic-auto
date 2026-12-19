"""Test mask gelembung harus ikut gradasi/shadow di dasar bubble.

pyscho apartment ch1 page-005 bubble-002: interior bubble tidak rata. Bagian
atas putih bersih, bagian bawah bergradasi ke abu-abu muda. Ambang "terang"
yang ketat membuat komponen berhenti di tengah bubble, sehingga mask aman hanya
268 px dari bubble yang tingginya ~376 px. Akibatnya blok teks dipusatkan ke
bagian atas bubble: jarak atas ~30 px, jarak bawah ~200 px.

Mask sekarang ditumbuhkan ke piksel terang-versi-longgar yang menyambung,
dengan dua penjaga: pertumbuhan yang menyentuh tepi crop (bocor menembus garis
bubble) atau yang areanya >1.8x komponen ketat dibatalkan.

Jalankan: PYTHONPATH=<root> .venv/bin/python tests/test_enclosed_bubble_gradient.py
"""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from enclosed_bubble import enclosed_bubble_mask  # noqa: E402

W, H = 700, 560
BUBBLE = (60, 70, 520, 440)          # x1, y1, x2, y2 gelembung sintetis


def bubble_page(gradient=True):
    page = np.full((H, W, 3), 96, np.uint8)
    x1, y1, x2, y2 = BUBBLE
    cv2.ellipse(page, ((x1 + x2) // 2, (y1 + y2) // 2),
                ((x2 - x1) // 2, (y2 - y1) // 2), 0, 0, 360, (18, 18, 18), -1)
    inner = ((x2 - x1) // 2 - 6, (y2 - y1) // 2 - 6)
    cv2.ellipse(page, ((x1 + x2) // 2, (y1 + y2) // 2), inner, 0, 0, 360,
                (250, 250, 252), -1)
    if gradient:
        # dasar bubble bergradasi turun ke ~ (214,214,224): masih "terang" buat
        # mata, tapi gagal ambang ketat min>215 / ptp<32.
        ys = np.arange(H)[:, None]
        start = (y1 + y2) // 2
        ramp = np.clip((ys - start) / max(1, y2 - start), 0, 1)
        tint = np.repeat(ramp, W, axis=1)
        base = page.astype(float)
        for channel, target in enumerate((214, 214, 224)):
            base[..., channel] = (base[..., channel] * (1 - tint * .14)
                                  + target * tint * .14)
        page = base.astype(np.uint8)
        # batasi perubahan hanya di dalam ellipse supaya latar tetap gelap
        outside = np.ones((H, W), bool)
        cv2.ellipse(outside.astype(np.uint8), ((x1 + x2) // 2, (y1 + y2) // 2),
                    inner, 0, 0, 360, 0, -1)
        page = np.where(outside[..., None], page, np.full_like(page, 96))
    return page


RAW_BOX = {"x": 170, "y": 200, "width": 240, "height": 110}


class EnclosedBubbleGradientTest(unittest.TestCase):
    def test_mask_ikut_gradasi_dasar_bubble(self):
        page = bubble_page()
        result = enclosed_bubble_mask(page, RAW_BOX, [])
        self.assertIsNotNone(result, "gelembung tertutup harus terdeteksi")
        (left, top, right, bottom), mask = result
        self.assertGreater(bottom, 410,
                           f"mask berhenti di {bottom}; dasar bubble ~{BUBBLE[3]}")
        self.assertLess(top, 105, "atap bubble juga harus ikut masuk mask")

    def test_tanpa_gradasi_tetap_seperti_dulu(self):
        page = bubble_page(gradient=False)
        (left, top, right, bottom), mask = enclosed_bubble_mask(page, RAW_BOX, [])
        self.assertGreater(bottom, 410)
        self.assertLess(top, 105)

    def test_tidak_bocor_ke_latar(self):
        page = bubble_page()
        (left, top, right, bottom), mask = enclosed_bubble_mask(page, RAW_BOX, [])
        self.assertGreater(left, BUBBLE[0], "mask tidak boleh menembus garis kiri")
        self.assertLess(right, BUBBLE[2], "mask tidak boleh menembus garis kanan")
        self.assertGreater(top, BUBBLE[1])
        self.assertLess(bottom, BUBBLE[3])
        ink = np.count_nonzero(mask)
        self.assertLess(ink, (BUBBLE[2] - BUBBLE[0]) * (BUBBLE[3] - BUBBLE[1]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
