import unittest

from miniprefix.benchmarks.prefill_report import STAGES, SUBSETS, summarize, validate


def sample(mode, trial):
    row = dict.fromkeys(STAGES + SUBSETS, '0')
    if trial == -1:
        row.update(qkv='2000000', attention='4000000', kv_write='1000000',
                   quantize='1500000', softmax='1000000')
    row.update(batch='2', length='64', pct='90', hit='57', ragged='0', kv='paged',
               mode=mode, trial=str(trial), tokens='14', identical='1', cow_pages='2',
               ttft_ms='10 10' if mode=='batch' else '4 10', prefill_ms='10',
               decode_ms='12', steps='4', prefill_cpu_ms='15', decode_cpu_ms='16',
               kv_bytes='1024', base_bytes='2048', peak_bytes='2304', retained_bytes='128')
    return row


class PrefillReportTests(unittest.TestCase):
    def setUp(self):
        self.rows = [sample(mode, i) for i in (-1, 0, 1) for mode in ('serial', 'batch')]

    def test_separate_work_and_history(self):
        serial, batch = list(summarize(self.rows, 2))
        self.assertEqual(serial['requests'], 4)
        self.assertEqual(serial['ttft_p50_ms'], 4)
        self.assertEqual(batch['ttft_p50_ms'], 10)
        self.assertEqual(batch['tpot_p99_ms'], 3)
        self.assertEqual(serial['burst_p99_ms'], 10)
        self.assertEqual(serial['first_request_ms'], 4)
        self.assertEqual(batch['decode_cpu_ms_per_step'], 4)
        self.assertEqual(batch['new_tok_s'], 1400)
        self.assertEqual(batch['prompt_tok_s'], 12800)
        self.assertEqual(batch['projection_ms'], 2)
        self.assertEqual(batch['unattributed_ms'], 3)

    def test_attention_pairs(self):
        rows = [dict(sample('batch', i), mode=mode, profile_team=str(team if i == -1 else 0))
                for i in (-1, 0, 1) for mode, team in [('baseline', 1), ('parallel', 4)]]
        self.assertEqual([r['profile_team'] for r in summarize(rows, 2)], [1, 4])
        for i, change in [(0, dict(profile_team='4')), (1, dict(profile_team='1')),
                          (2, dict(profile_team='1')), (0, dict(ttft_ms='4 10')),
                          (1, dict(mode='batch'))]:
            with self.subTest(i=i, change=change), self.assertRaises(ValueError):
                validate({**rows[i], **change})

    def test_operator_control(self):
        rows = [dict(sample('batch', i), mode=mode, operator_team='4' if i==-1 else '0')
                for i in (-1,0,1) for mode in ('baseline','optimized')]
        for row in summarize(rows,2):
            self.assertEqual(row['attention_threads'],4)
            self.assertEqual(row['projection_excl_quantize_ms'],0.5)
        for change in [dict(operator_team='1'),dict(operator_team='2'),dict(profile_team='4'),
                       dict(mode='parallel')]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                list(summarize([dict(rows[0],**change)] + rows[1:],2))

    def test_ragged_work(self):
        row = dict(self.rows[0], ragged='1', pct='0', hit='0', cow_pages='0', tokens='96')
        validate(row)
        with self.assertRaises(ValueError):
            validate(dict(row, tokens='128'))

    def test_unpaired_and_duplicate(self):
        for rows in (self.rows[:-1], self.rows[1:], self.rows + self.rows[:1], []):
            with self.assertRaises(ValueError):
                list(summarize(rows, 2))

    def test_bad_measurements(self):
        for change in (dict(identical='0'),dict(peak_bytes='2048'),dict(hit='58'),
                       dict(cow_pages='0'),dict(ttft_ms='1 10'),dict(softmax='5000000'),
                       dict(decode_cpu_ms='nan'),dict(qkv='12000000'),dict(trial='1')):
            with self.subTest(change=change), self.assertRaises(ValueError):
                validate({**self.rows[1], **change})
