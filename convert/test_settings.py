"""A pixel size is never guessed. python -m unittest test_settings"""
import json, os, tempfile, unittest
import settings as S

MR243 = os.path.join(os.path.dirname(os.path.abspath(__file__)), '../settings/001762.json')
xml = lambda x, y=None: f'<a xmp:PixelWidth="{x}" xmp:PixelHeight="{y or x}"/>'


class PixelSize(unittest.TestCase):
    def setUp(self): self.c = S.load(MR243)

    def stops(self, word, *a):
        with self.assertRaises(SystemExit) as e: S.pixel_size(*a)
        self.assertIn(word, str(e.exception))

    def test_stated(self):
        self.assertEqual(S.pixel_size(xml(0.438748), 'a', False, self.c), (0.438748, None))
        self.assertEqual(S.pixel_size(xml(0.439701), 'aDF', True, self.c), (0.439701, None))

    def test_another_size_stops(self):
        self.stops('0.5', xml(0.5), 'a', False, self.c); self.stops('dark', xml(0.438748), 'aDF', True, self.c); self.stops('square', xml(0.438748, 0.5), 'a', False, self.c)

    def test_no_size_stops_unless_given(self):
        self.stops('no pixel size', '', 'new', False, self.c); self.stops('no pixel size', '', 'new', False, dict(pixel_um=self.c['pixel_um']))
        um, why = S.pixel_size('', 'mr243FS_c19_s73a', False, self.c); self.assertEqual(um, 0.438748); self.assertTrue(why)

    def test_a_settings_file_without_the_values_stops(self):
        for change, word in ((dict(convert={}), 'pixel_um.bright'), (dict(subject=''), 'subject'), (dict(convert=dict(pixel_um=dict(bright=1, dark=1), no_pixel_size=dict(um=1, files=['a']))), 'why')):
            with tempfile.TemporaryDirectory() as d:
                p = d + '/s.json'; json.dump({**json.load(open(MR243)), **change}, open(p, 'w'))
                with self.assertRaises(SystemExit) as e: S.load(p)
                self.assertIn(word, str(e.exception))


if __name__ == '__main__': unittest.main()
