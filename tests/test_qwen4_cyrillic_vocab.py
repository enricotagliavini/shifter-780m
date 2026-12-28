import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

TOOL = Path(__file__).resolve().parents[1] / 'tools' / 'build_qwen4_cyrillic_vocab.py'
spec = importlib.util.spec_from_file_location('q4_vocab', TOOL)
q4 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(q4)


class Qwen4CyrillicVocabTests(unittest.TestCase):
    def test_published_order_is_complete_and_exclusive(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'order.txt'
            q4.publish(path, '1\n2\n')
            with self.assertRaises(FileExistsError):
                q4.publish(path, '3\n')
            self.assertEqual(list(path.parent.iterdir()), [path])
            self.assertEqual(path.read_text(), '1\n2\n')

    def test_decodes_bytelevel_and_literal_cyrillic(self):
        encoder = {b: ch for ch, b in q4.BYTE_DECODER.items()}
        encoded = ''.join(encoder[b] for b in ' привет'.encode())
        self.assertTrue(q4.has_cyrillic(encoded))
        self.assertTrue(q4.has_cyrillic('Привет'))
        self.assertFalse(q4.has_cyrillic('hello'))
        self.assertFalse(q4.has_cyrillic('Ã'))  # incomplete UTF-8 byte is not a character

    def test_preserves_baseline_then_cyrillic_then_default(self):
        # Four virtual special IDs are reserved by engine even if tokenizer omits them.
        vocab = {f'word{i}': i for i in range(24)}
        vocab['привет'] = 22
        del vocab['word22']
        order, stats = q4.build_order(vocab, 16, 8, 24, 28, 12, 24)
        self.assertEqual(order, [12, 0, 1, 2, 22, 3, 4, 5, 6, 7, 8, 9])
        self.assertEqual(stats['cyrillic_covered'], 1)
        self.assertEqual(stats['cyrillic_added'], 1)
        self.assertEqual(len(set(order) | set(range(24, 28))), 16)

    def test_sparse_tokenizer_does_not_shift_the_checkpoint_baseline(self):
        order, stats = q4.build_order({'x': 0, 'й': 15}, 12, 8, 16, 20, 7, 16)
        self.assertEqual(order[:5], [7, 0, 1, 2, 15])
        self.assertEqual(stats['size'], 12)

    def test_capacity_fails_before_output(self):
        vocab = {f'w{i}': i for i in range(16)}
        vocab['я'] = 15
        del vocab['w15']
        with self.assertRaisesRegex(ValueError, 'not enough slots'):
            q4.build_order(vocab, 8, 8, 16, 20, 3, 16)
        with self.assertRaisesRegex(ValueError, 'multiples of 4'):
            q4.build_order(vocab, 10, 8, 16, 20, 3, 16)

    def test_added_tokens_and_conflict(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'tokenizer.json'
            p.write_text(json.dumps({'model': {'vocab': {'a': 0}},
                                     'added_tokens': [{'content': 'й', 'id': 1}]}))
            self.assertEqual(q4.load_vocab(p), {'a': 0, 'й': 1})
            p.write_text(json.dumps({'model': {'vocab': {'a': 0}},
                                     'added_tokens': [{'content': 'a', 'id': 1}]}))
            with self.assertRaises(ValueError):
                q4.load_vocab(p)


if __name__ == '__main__':
    unittest.main()
