import unittest

from miniprefix.benchmarks import ffn_tiles
from miniprefix.benchmarks.vnni_pressure import loop_stats

from miniprefix.benchmarks.prefill_gemm_report import (
    SHAPES, THREADS, expected, summarize, validate, work,
)


def samples(paged):
    for mode, stage, m, batch, tokens in expected(paged):
        k, widths = SHAPES[stage]
        for n in THREADS:
            active = [1 if paged and w == 192 else min(n, w//64) for w in widths]
            yield dict(mode=mode, stage=stage, rows=m, batch=batch, tokens=tokens,
                       layers=30 if paged and stage != "head" else 1, k=k,
                       widths="+".join(map(str, widths)), threads=n,
                       active="+".join(map(str, active)), trial=0,
                       ns=(16000 if mode == "flushed" else 8000)//n,
                       prefill_ns=80000//n if paged else 0, identical="1")


class PrefillGemmReportTests(unittest.TestCase):
    def test_traffic(self):
        # Partial G64 group, one shared activation, three weight matrices.
        self.assertEqual(work(2,65,(3,2,2)), (1820,511,146,56))

    def test_projection_sweep(self):
        rows = list(samples(False))
        data = list(summarize(rows,1,False))
        self.assertEqual(len(data),400)
        for row in data:
            self.assertEqual(row["speedup"],row["threads"])
            self.assertEqual(row["paired_flush_over_reuse"],2)
            self.assertAlmostEqual(row["effective_GB_s"]*row["ops_per_byte"],row["GOP_s"])
        for broken in (rows[:-1], rows+rows[:1], []):
            with self.assertRaises(ValueError):
                list(summarize(broken,1,False))

    def test_model_sweep(self):
        rows = list(samples(True))
        data = list(summarize(rows,1,True))
        self.assertEqual(len(data),140)
        for row in data:
            self.assertEqual(row["projection_share"],0.5)
            self.assertEqual(row["rows"], row["batch"] if row["stage"]=="head" else row["tokens"])
            self.assertAlmostEqual(row["median_us_per_layer"]*row["layers"],8/row["threads"])
        head = rows[-1]
        for change in [dict(rows=1024),dict(identical="0"),dict(ns=0),dict(layers=30),
                       dict(k=1536),dict(active="1"),dict(threads=3)]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                validate({**head,**change})
        with self.assertRaises(ValueError):
            list(summarize(rows[:-1]+[dict(head,prefill_ns=99999)],1,True))
        with self.assertRaises(ValueError):
            list(summarize([dict(r,prefill_ns=r["ns"]) for r in rows],1,True))


class TileReportTests(unittest.TestCase):
    def test_inner_loop_only(self):
        lines = [" 0: vmovdqu YMMWORD PTR [rsp+0x80],ymm8",
                 " 5: vmovdqu ymm1,YMMWORD PTR [rbp+0x20]"]
        lines += [f" {10+i:x}: vpdpbusd ymm{i},ymm1,ymm2" for i in range(8)]
        lines += [" 20: vmovdqu YMMWORD PTR [rbp+0x20],ymm0", " 25: jb 0x5"]
        stats = loop_stats("\n".join(lines))
        self.assertEqual(stats["ymm_names"], 8)
        self.assertEqual(stats["vector_stack_stores"], 1)
        self.assertEqual(stats["vector_stack_loads"], 1)
        with self.assertRaises(ValueError):
            loop_stats("\n".join(lines[:-1]))

    def test_tile_pairing(self):
        for paged in (False, True):
            rows = []
            for r in samples(paged):
                if paged:
                    if r["threads"] < 4 or r["tokens"] < 16:
                        continue
                elif r["stage"] not in ffn_tiles.FFN or r["rows"] < 8 or r["mode"] != "reuse":
                    continue
                for tile in (*ffn_tiles.TILES, *(("auto",) if paged else ())):
                    factor = 1 if tile == "baseline" else 2
                    rows.append(dict(r, mode=tile, ns=r["ns"]//factor,
                                     prefill_ns=r["prefill_ns"]//factor))
            output = list(ffn_tiles.summarize(rows, 1, paged))
            self.assertEqual(len(output), 240 if paged else 384)
            if paged:
                paired = [r for r in rows if r["mode"] in ("baseline", "auto")]
                self.assertEqual(len(list(ffn_tiles.summarize(paired,1,True,True))),96)
            for row in output:
                self.assertEqual(row["speedup"], 1 if row["tile"]=="baseline" else 2)
                if row["stage"]=="total":
                    self.assertGreater(row["prefill_tok_s"], 0)
                    self.assertEqual(row["GOP_s"], "")
                else:
                    self.assertGreater(row["effective_GB_s"], 0)
            for bad in (rows[:-1], rows+rows[:1], [dict(rows[0], identical="0")]+rows[1:]):
                with self.assertRaises(ValueError):
                    list(ffn_tiles.summarize(bad, 1, paged))
