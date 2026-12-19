import unittest
import cv2
import numpy as np
from source_text_color import source_text_color


class SourceTextColorTests(unittest.TestCase):
    def sample(self,color,background=(255,255,255),outline=None):
        clean=np.full((100,320,3),background,np.uint8);raw=clean.copy()
        if outline is not None:cv2.putText(raw,'RAW TEXT',(12,65),cv2.FONT_HERSHEY_SIMPLEX,1.3,outline,7,cv2.LINE_AA)
        cv2.putText(raw,'RAW TEXT',(12,65),cv2.FONT_HERSHEY_SIMPLEX,1.3,color,3,cv2.LINE_AA)
        return source_text_color(raw,clean,{'x':5,'y':20,'width':300,'height':60})

    def test_red_fill_not_black_outline(self):
        style=self.sample((230,20,30),outline=(0,0,0))
        self.assertEqual(style['color_source'],'RAW_GLYPH_COLOR')
        self.assertGreater(style['color'][0],200);self.assertLess(style['color'][1],60)

    def test_blue_and_yellow(self):
        for color in ((20,50,230),(245,210,10)):
            result=self.sample(color,background=(40,40,40))
            self.assertTrue(np.max(np.abs(np.array(result['color'])-color))<20)

    def test_red_background_does_not_make_black_text_red(self):
        result=self.sample((0,0,0),background=(220,20,20))
        self.assertEqual(result['color'],(0,0,0))

    def test_white_text_on_light_art_keeps_white(self):
        result=self.sample((255,255,255),background=(160,170,180))
        self.assertEqual(result['color'],(255,255,255))

    def test_near_tied_black_core_and_white_outline_keeps_black_fill(self):
        clean=np.full((100,320,3),(150,170,190),np.uint8);raw=clean.copy()
        cv2.putText(raw,'RAW TEXT',(12,65),cv2.FONT_HERSHEY_SIMPLEX,1.3,(255,255,255),6,cv2.LINE_AA)
        cv2.putText(raw,'RAW TEXT',(12,65),cv2.FONT_HERSHEY_SIMPLEX,1.3,(0,0,0),4,cv2.LINE_AA)
        result=source_text_color(raw,clean,{'x':5,'y':20,'width':300,'height':60})
        self.assertEqual(result['color'],(0,0,0))

    def test_unchanged_colored_background_is_not_a_glyph(self):
        raw=np.full((50,100,3),(230,0,0),np.uint8)
        result=source_text_color(raw,raw.copy(),{'x':0,'y':0,'width':100,'height':50})
        self.assertEqual(result['color_source'],'BACKGROUND_CONTRAST_FALLBACK')

    def test_strong_vertical_raw_gradient_is_preserved(self):
        clean=np.full((120,240,3),25,np.uint8);raw=clean.copy()
        mask=np.zeros((120,240),np.uint8)
        cv2.putText(mask,'WOW',(15,85),cv2.FONT_HERSHEY_SIMPLEX,2.2,255,8,cv2.LINE_AA)
        for y in range(120):
            color=np.array((250-round(y*1.3),40,30+round(y*1.5))).clip(0,255)
            raw[y][mask[y]>0]=color
        result=source_text_color(raw,clean,{'x':0,'y':0,'width':240,'height':120})
        self.assertEqual(result['fill_mode'],'linear_gradient')


class OutlineTests(SourceTextColorTests):
    def test_purple_white_keyline(self):
        result=self.sample((22,10,81),background=(8,8,12),outline=(255,255,255))
        self.assertEqual(result['outline_color'],(255,255,255))
        self.assertEqual(result['outline_source'],'RAW_GLYPH_RING')
    def test_red_white_keyline(self):
        result=self.sample((108,13,14),background=(0,0,0),outline=(255,255,255))
        self.assertEqual(result['outline_color'],(255,255,255))

    def test_single_removed_art_patch_is_not_colored_glyph(self):
        clean=np.zeros((100,200,3),np.uint8);raw=clean.copy()
        raw[20:60,30:90]=(200,20,30)
        result=source_text_color(raw,clean,{'x':0,'y':0,'width':200,'height':100})
        self.assertEqual(result['color_source'],'BACKGROUND_CONTRAST_FALLBACK')

    def test_noisy_color_remains_solid(self):
        clean=np.full((120,240,3),20,np.uint8);raw=clean.copy()
        mask=np.zeros((120,240),np.uint8)
        cv2.putText(mask,'WOW',(15,85),cv2.FONT_HERSHEY_SIMPLEX,2.2,255,8)
        rng=np.random.default_rng(5)
        colors=np.stack([rng.integers(150,250,mask.shape),rng.integers(0,50,mask.shape),rng.integers(10,60,mask.shape)],axis=2)
        raw[mask>0]=colors[mask>0]
        self.assertEqual(source_text_color(raw,clean,{'x':0,'y':0,'width':240,'height':120})['fill_mode'],'solid')


class PaletteTests(unittest.TestCase):
    def test_close_colors_unify_but_red_stays_distinct(self):
        from source_text_color import harmonize_palette
        styles={str(i):{'color':c,'color_source':'RAW_GLYPH_COLOR','color_confidence':.9,'fill_mode':'solid'} for i,c in enumerate([(38,108,144),(38,127,172),(120,10,10)])}
        harmonize_palette(styles)
        self.assertEqual(styles['0']['color'],styles['1']['color'])
        self.assertEqual(styles['2']['color'],(120,10,10))
    def test_gradient_and_weak_samples_do_not_join_palette(self):
        from source_text_color import harmonize_palette
        styles={'a':{'color':(50,100,150),'color_source':'RAW_GLYPH_COLOR','color_confidence':.4,'fill_mode':'solid'},'b':{'color':(51,101,151),'color_source':'RAW_GLYPH_COLOR','color_confidence':.9,'fill_mode':'linear_gradient'}}
        harmonize_palette(styles)
        self.assertNotIn('palette_source',styles['a'])
        self.assertNotIn('palette_source',styles['b'])

    def test_dark_glyph_with_warm_fringe_keeps_black(self):
        clean=np.full((100,320,3),255,np.uint8);raw=clean.copy()
        cv2.putText(raw,'RAW TEXT',(12,65),cv2.FONT_HERSHEY_SIMPLEX,1.3,(120,85,65),5,cv2.LINE_AA)
        cv2.putText(raw,'RAW TEXT',(12,65),cv2.FONT_HERSHEY_SIMPLEX,1.3,(10,10,10),4,cv2.LINE_AA)
        result=source_text_color(raw,clean,{'x':5,'y':20,'width':300,'height':60})
        self.assertEqual(result['color'],(0,0,0))

    def test_dark_neutral_around_red_on_black_does_not_override_red(self):
        clean=np.zeros((100,320,3),np.uint8);raw=clean.copy()
        cv2.putText(raw,'RAW TEXT',(12,65),cv2.FONT_HERSHEY_SIMPLEX,1.3,(255,255,255),7,cv2.LINE_AA)
        cv2.putText(raw,'RAW TEXT',(12,65),cv2.FONT_HERSHEY_SIMPLEX,1.3,(100,10,10),3,cv2.LINE_AA)
        result=source_text_color(raw,clean,{'x':5,'y':20,'width':300,'height':60})
        self.assertEqual(result['color_source'],'RAW_GLYPH_COLOR')
        self.assertEqual(result['outline_color'],(255,255,255))

    def test_pale_gold_on_white_is_color_without_white_outline(self):
        clean=np.full((100,320,3),255,np.uint8);raw=clean.copy()
        cv2.putText(raw,'RAW TEXT',(12,65),cv2.FONT_HERSHEY_SIMPLEX,1.3,(210,198,170),3,cv2.LINE_AA)
        result=source_text_color(raw,clean,{'x':5,'y':20,'width':300,'height':60})
        self.assertEqual(result['color_source'],'RAW_GLYPH_COLOR')
        self.assertNotIn('outline_color',result)

    def test_dark_purple_shading_is_not_black_outline(self):
        clean=np.full((100,320,3),255,np.uint8);raw=clean.copy()
        cv2.putText(raw,'RAW TEXT',(12,65),cv2.FONT_HERSHEY_SIMPLEX,1.3,(40,5,35),5,cv2.LINE_AA)
        cv2.putText(raw,'RAW TEXT',(12,65),cv2.FONT_HERSHEY_SIMPLEX,1.3,(80,15,65),3,cv2.LINE_AA)
        result=source_text_color(raw,clean,{'x':5,'y':20,'width':300,'height':60})
        self.assertNotEqual(result.get('outline_color'),(0,0,0))
