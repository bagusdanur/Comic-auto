import unittest
import cv2
import numpy as np
from source_text_color import source_text_color
from source_typography import classify_comic_font_profile
from typeset_engine_v5 import sanitize_for_font, _apply_panel_border_barrier
from enclosed_bubble import enclosed_bubble_mask
from title_logo_guard import is_decorative_title_logo


class ProTypesetUpgradeTests(unittest.TestCase):
    def test_sanitize_strips_markdown_escapes_and_handles_tofu(self):
        ww = 'assets/fonts/wildwords/CC Wild Words Roman.ttf'
        ui = 'assets/fonts/pro/Barlow-Medium.ttf'
        self.assertEqual(sanitize_for_font(r'ANJ\*R BLOO\*\*\*', ww), 'ANJ*R BLOO***')
        self.assertNotIn('~', sanitize_for_font('MAKASIH~!', ww))
        # Wild Words lacks middle dot -> must replace cleanly (no tofu box)
        sanitized_ww = sanitize_for_font('@NAHI** \u00b7 BARUSAN.', ww)
        self.assertNotIn('\u00b7', sanitized_ww)
        # Barlow UI supports middle dot natively
        sanitized_ui = sanitize_for_font('@NAHI** \u00b7 BARUSAN.', ui)
        self.assertIn('\u00b7', sanitized_ui)

    def test_white_text_on_light_blue_button_stays_white(self):
        back = np.full((60, 220, 3), (191, 209, 226), dtype=np.uint8)
        raw = back.copy()
        cv2.putText(raw, 'POST DELET', (15, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
        st = source_text_color(raw, back, {'x': 5, 'y': 5, 'width': 210, 'height': 50})
        self.assertEqual(st['color'], (255, 255, 255))
        self.assertEqual(st['color_source'], 'RAW_DOMINANT_LIGHT_CORE')

    def test_mid_gray_ui_text_preserved(self):
        back = np.full((50, 260, 3), 255, dtype=np.uint8)
        raw = back.copy()
        cv2.putText(raw, '@NAHI JUST NOW', (10, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (145, 145, 145), 2, cv2.LINE_AA)
        st = source_text_color(raw, back, {'x': 5, 'y': 5, 'width': 250, 'height': 40})
        self.assertEqual(st['color_source'], 'RAW_GLYPH_NEUTRAL_GRAY')
        self.assertGreater(st['color'][0], 90)
        self.assertLess(st['color'][0], 170)

    def test_panel_border_barrier_blocks_crossing_frame(self):
        clean = np.full((200, 300, 3), 255, dtype=np.uint8)
        clean[140:145, :] = 10  # black horizontal panel border
        mask = np.full((200, 300), 255, dtype=np.uint8)
        guarded = _apply_panel_border_barrier(clean, (0, 0, 300, 200), mask, (150, 70))
        self.assertTrue(np.any(guarded[:130, :] > 0))
        self.assertFalse(np.any(guarded[140:, :] > 0))

    def test_dark_spiky_bubble_enclosed_mask(self):
        img = np.full((360, 360, 3), 255, dtype=np.uint8)
        cv2.circle(img, (180, 180), 110, (12, 12, 12), -1)
        # Thin panel border crossing the dark bubble
        img[250:254, :] = 10
        cv2.putText(img, 'NOT MARRIED!', (95, 190), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 3, cv2.LINE_AA)
        res = enclosed_bubble_mask(img, {'x': 90, 'y': 155, 'width': 180, 'height': 50}, [])
        self.assertIsNotNone(res)
        bounds, mask = res
        self.assertGreater(mask.shape[0], 100)
        self.assertGreater(mask.shape[1], 100)

    def test_font_profile_routing_varieties(self):
        white = np.full((400, 400, 3), 255, dtype=np.uint8)
        dark = np.full((400, 400, 3), 15, dtype=np.uint8)
        bbox = {'x': 50, 'y': 50, 'width': 200, 'height': 80}
        p_hw = classify_comic_font_profile({'text': 'You look so pretty today.', 'style': 'dialogue', 'bbox': bbox}, {'surface_type': 'ARTWORK_TEXT'}, {'raw_bold_score': 1.2}, white, white, False)
        self.assertEqual(p_hw['font_variant'], 'regular')  # SINGLE_FONT_MODE
        self.assertEqual(p_hw['case_mode'], 'preserve')
        p_ui = classify_comic_font_profile({'text': '@NAHI** · JUST NOW.', 'style': 'narration', 'bbox': bbox}, {'surface_type': 'BUBBLE_FLAT'}, {'raw_bold_score': 1.5, 'raw_glyph_height': 16}, white, white, False)
        self.assertEqual(p_ui['font_variant'], 'regular')  # SINGLE_FONT_MODE
        p_th = classify_comic_font_profile({'text': 'COULD IT BE...', 'style': 'thought', 'bbox': bbox}, {'surface_type': 'BUBBLE_FLAT'}, {'raw_bold_score': 1.5}, white, white, True)
        self.assertEqual(p_th['font_variant'], 'regular')  # SINGLE_FONT_MODE
        p_dk = classify_comic_font_profile({'text': 'NOT MARRIED!', 'style': 'shout', 'bbox': bbox}, {'surface_type': 'CHAT_UI'}, {'raw_bold_score': 2.5}, dark, dark, True)
        self.assertEqual(p_dk['font_variant'], 'regular')  # SINGLE_FONT_MODE

    def test_decorative_title_logo_guard(self):
        img = np.full((400, 690, 3), 255, dtype=np.uint8)
        # Blue top words + pink bottom words extending beyond partial OCR box
        cv2.putText(img, 'The Girl I Saved', (60, 150), cv2.FONT_HERSHEY_SCRIPT_COMPLEX, 2.2, (20, 90, 210), 8, cv2.LINE_AA)
        cv2.putText(img, 'Wants Me', (120, 250), cv2.FONT_HERSHEY_SCRIPT_COMPLEX, 2.4, (220, 50, 140), 9, cv2.LINE_AA)
        self.assertTrue(is_decorative_title_logo(img, {'x': 55, 'y': 80, 'width': 460, 'height': 120}))
        # Normal black dialogue text is NOT a logo
        plain = np.full((400, 690, 3), 255, dtype=np.uint8)
        cv2.putText(plain, 'HELLO THERE', (100, 180), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (10, 10, 10), 4, cv2.LINE_AA)
        self.assertFalse(is_decorative_title_logo(plain, {'x': 90, 'y': 120, 'width': 450, 'height': 120}))


    def test_touching_letters_ester_erased_in_flat_glyph_fill(self):
        from remove_text_test import flat_glyph_fill_mask
        img = np.full((120, 260, 3), 255, dtype=np.uint8)
        # Wide touching letters (e.g. "ESTER" fused 90x28px) must still be erased
        cv2.rectangle(img, (60, 45), (150, 73), (10, 10, 10), -1)
        permitted = np.zeros((120, 260), dtype=np.uint8)
        permitted[35:85, 45:170] = 255
        mask = flat_glyph_fill_mask(img, permitted, [{'bbox': {'x': 55, 'y': 40, 'width': 110, 'height': 37}}])
        self.assertGreater(int(mask[60, 105]), 0)


if __name__ == '__main__':
    unittest.main()
