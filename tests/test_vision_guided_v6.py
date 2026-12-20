import unittest
import numpy as np
from container_consistency import enforce_container_consistency, resolve_containers


class VisionGuidedContainerLockTests(unittest.TestCase):
    def test_system_panel_siblings_locked_to_same_font_and_color(self):
        # Dark blue translucent RPG system panel with 3 lines inside
        clean = np.full((500, 500, 3), (20, 35, 70), dtype=np.uint8)
        groups = [
            {"id": "b1", "text": "[SYSTEM NOTIFICATION]", "bbox": {"x": 80, "y": 80, "width": 320, "height": 40}, "container_id": "s0_sys1", "visual_role": "system_panel"},
            {"id": "b2", "text": "You have 1 year left to live.", "bbox": {"x": 80, "y": 140, "width": 320, "height": 45}, "container_id": "s0_sys1", "visual_role": "dialogue"},
            {"id": "b3", "text": "QUEST: SURVIVE", "bbox": {"x": 80, "y": 210, "width": 300, "height": 40}, "container_id": "s0_sys1", "visual_role": "shout"},
        ]
        styles = {
            "b1": {"color": (240, 240, 240), "color_source": "RAW_DOMINANT_LIGHT_CORE"},
            "b2": {"color": (120, 130, 140), "color_source": "RAW_GLYPH_SAMPLE"},
            "b3": {"color": (220, 40, 40), "color_source": "RAW_GLYPH_COLOR", "color_confidence": 0.9},
        }
        dirs = enforce_container_consistency(groups, {}, styles, clean)
        # All 3 must share system_panel role & same container_id!
        self.assertEqual(dirs["b1"]["visual_role"], "system_panel")
        self.assertEqual(dirs["b2"]["visual_role"], "system_panel")
        self.assertEqual(dirs["b3"]["visual_role"], "system_panel")
        self.assertEqual(dirs["b1"]["container_id"], dirs["b2"]["container_id"])
        # Neutral lines locked to crisp white; vivid red accent preserved!
        self.assertEqual(dirs["b1"]["forced_color"], (255, 255, 255))
        self.assertEqual(dirs["b2"]["forced_color"], (255, 255, 255))
        self.assertEqual(dirs["b3"]["forced_color"], (220, 40, 40))

    def test_vision_skip_logo_and_noise_preserved(self):
        clean = np.full((300, 300, 3), 255, dtype=np.uint8)
        groups = [
            {"id": "b1", "text": "Title", "bbox": {"x": 10, "y": 10, "width": 200, "height": 80}, "visual_role": "skip_logo"},
            {"id": "b2", "text": "of", "bbox": {"x": 50, "y": 150, "width": 100, "height": 100}, "visual_role": "skip_noise"},
        ]
        dirs = enforce_container_consistency(groups, {}, {}, clean)
        self.assertEqual(dirs["b1"]["skip_reason"], "VISION_SKIP_LOGO")
        self.assertEqual(dirs["b2"]["skip_reason"], "VISION_SKIP_NOISE")

    def test_same_multi_bubble_container_gets_uniform_role(self):
        clean = np.full((400, 400, 3), 255, dtype=np.uint8)
        groups = [
            {"id": "b1", "text": "SO?", "bbox": {"x": 50, "y": 40, "width": 140, "height": 60}, "container_id": "s0_c1", "visual_role": "dialogue"},
            {"id": "b2", "text": "LET'S GO.", "bbox": {"x": 60, "y": 120, "width": 140, "height": 60}, "container_id": "s0_c1", "visual_role": "dialogue"},
            {"id": "b3", "text": "OKAY!", "bbox": {"x": 50, "y": 200, "width": 140, "height": 60}, "container_id": "s0_c1", "visual_role": "narration"},
        ]
        dirs = enforce_container_consistency(groups, {}, {}, clean)
        self.assertEqual({dirs[k]["font_variant"] for k in ("b1", "b2", "b3")}, {"regular"})


    def test_bright_cyan_system_panel_respects_white_hint_and_caps(self):
        # Bright glowing cyan panel (~rgb 40,220,255 -> lum ~172) with white text + cyan bleed sample
        clean = np.full((300, 400, 3), (40, 220, 255), dtype=np.uint8)
        groups = [
            {
                "id": "b1",
                "text": "100 PLAYERS HAVE ALREADY BEEN DEPLOYED TO THIS MAP. SURVIVE FOR AT LEAST 3 MONTHS!",
                "bbox": {"x": 40, "y": 40, "width": 300, "height": 120},
                "visual_role": "system_panel",
                "container_id": "s0_sys1",
                "text_color_hint": "white",
            },
        ]
        styles = {
            "b1": {"color": (22, 191, 231), "color_source": "RAW_GLYPH_COLOR", "color_confidence": 0.9},
        }
        dirs = enforce_container_consistency(groups, {}, styles, clean)
        self.assertEqual(dirs["b1"]["forced_color"], (255, 255, 255))
        self.assertEqual(dirs["b1"]["case_mode"], "upper")
        self.assertEqual(dirs["b1"]["alignment"], "center")

    def test_padded_distance_transform_centers_full_rectangle(self):
        import cv2
        mask = np.full((156, 342), 255, dtype=np.uint8)
        d = cv2.distanceTransform(
            cv2.copyMakeBorder(mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0),
            cv2.DIST_L2,
            5,
        )[1:-1, 1:-1]
        py, px = np.nonzero(d >= float(d.max()) * 0.88)
        self.assertAlmostEqual(float(px.mean()), 170.5, delta=3.0)
        self.assertAlmostEqual(float(py.mean()), 77.5, delta=3.0)


if __name__ == "__main__":
    unittest.main()
