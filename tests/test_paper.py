"""CPU checks for the published workloads and paired comparisons."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from benchmark_utils import load_workload
from cache_preflight import inspect_grid
from panels import catalog, export, load_panel
from results import accuracy, auroc, ranks, read, speedups
from score import protocol, strategies, warmup


class PanelTests(unittest.TestCase):
    def test_fasta_roundtrip(self):
        with TemporaryDirectory() as base:
            out = Path(base) / 'panel'
            export('brca1-offset-2560', out)
            self.assertEqual(load_panel('brca1-offset-2560')[:2], load_workload(out)[:2])

    def test_reference_and_alternate_counts(self):
        main = [p for name, p in catalog().items() if '-' not in name]
        self.assertEqual(len(main), 9)
        self.assertEqual(sum(int(p['variants']) for p in main), 37264)

    def test_grid_token_accounting(self):
        for row in read('measurements/tokens.csv'):
            with self.subTest(gene=row['gene']):
                sequences, pairs, _ = load_panel(row['gene'].lower())
                stats, _ = inspect_grid(sequences, pairs, batch_size=4, spacing=1024, capped=False)
                self.assertEqual(stats['independent_model_input_tokens'], int(row['total_inputs']))
                self.assertEqual(stats['model_input_tokens_saved'], int(row['grid_avoided']))

    def test_long_window_has_separate_flash_settings(self):
        settings = protocol('brca1-128k-prefix')
        self.assertEqual(list(strategies(settings, 'host')), ['fixed'])
        phase = settings['flash_phases']['flash_context']
        self.assertEqual(phase['engine_overrides']['gpu_memory_utilization'], .5)
        self.assertEqual(settings['execution']['batch_size'], 1)
        self.assertEqual(settings['length'], 131072)
        self.assertEqual(protocol('brca1')['execution']['prefix_planner']['max_checkpoint_bytes'], 512 * 2**20)

    def test_flash_warmup_includes_reference(self):
        for name, backend in [('brca1-8k-centered', 'flash_context'), ('scn5a', 'flash_native_pool40')]:
            sequences, pairs, _ = load_panel(name)
            subset, selected = warmup(backend, protocol(name)['execution'], sequences, pairs)
            self.assertTrue(selected)
            self.assertTrue(all(p['reference_id'] in subset for p in selected))

    def test_controlled_checkpoint_cap(self):
        settings = protocol('ldlr-32768-prefix')
        methods = strategies(settings, 'host')
        self.assertEqual(methods['fixed_512mib']['checkpoint_cap_tokens'], 6144)
        self.assertIsNone(methods['fixed']['checkpoint_cap_tokens'])
        self.assertFalse(settings['execution']['uncapped_grid'])
        self.assertTrue(protocol('ldlr')['execution']['uncapped_grid'])

    def test_results(self):
        self.assertEqual(ranks([2, 1, 2, 3]), [2.5, 1, 2.5, 4])
        self.assertEqual(auroc([0, 1, 0, 1], [0, 0, 0, 1]), .75)
        assays = {g: (n, scores) for g, _, n, scores in accuracy()}
        self.assertEqual(assays['BRCA1'][0], 3893)
        self.assertAlmostEqual(assays['BRCA1'][1]['fixed'], .8775, places=4)
        self.assertAlmostEqual(assays['TP53'][1]['vortex'], -.6641, places=4)
        ratios = list(speedups())
        self.assertEqual(len(ratios), 9)
        self.assertTrue(all(len(values['fixed']) == 3 for _, values in ratios))
