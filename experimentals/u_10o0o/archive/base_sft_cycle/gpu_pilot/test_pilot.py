"""Checks for fixed input selection, row-level sampling, backup and batch metrics."""

import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE),str(HERE.parent)]
import base_cycle
import notebook as pilot_notebook
import pilot
import summarize


class PilotTests(unittest.TestCase):
    def setUp(self):
        self.sample=json.loads((HERE/"sample.json").read_text())
        self.scratch=tempfile.TemporaryDirectory()
        self.addCleanup(self.scratch.cleanup)
        self.root=Path(self.scratch.name)

    def test_fixed_sample(self):
        rows=self.sample["rows"]
        self.assertEqual(len({r["question_id"] for r in rows}),48)
        for k in (1,2,3,4):
            group=[r for r in rows if r["quartile"]==k]
            self.assertEqual(len(group),12)
            self.assertEqual(sum(bool(r["quality_criterion"]) for r in group),2)
        self.assertEqual(max(r["input_tokens"] for r in rows),5859)

    def test_generated_notebooks(self):
        for device,first in (("A100",True),("L4",False)):
            dest=self.root/(device+".ipynb")
            pilot_notebook.build(dest,device,first_twelve=first)
            cells=json.loads(dest.read_text())["cells"]
            names=[c["id"] for c in cells]
            self.assertLess(names.index("device"),names.index("install"))
            self.assertIn("batch-1-12",names)
            self.assertEqual("batch-4-48" in names,not first)
            for c in cells:
                if c["cell_type"]=="code":
                    compile("".join(c["source"]),c["id"],"exec")
            with self.assertRaises(FileExistsError):
                pilot_notebook.build(dest,device)

    def test_collect_and_restore_in_another_notebook(self):
        ids=[r["question_id"] for r in self.sample["rows"]]
        run=self.sample["study"]+"_a100_b1"
        dbdir=self.root/run
        doc="공시"
        doc_id=base_cycle.digest(doc)
        pool=base_cycle.Pool({q:("질문",(doc_id,)) for q in ids},{doc_id:doc},{"qa_sha256":self.sample["qa_sha256"]})
        base_cycle.run_batch(dbdir,pool,{"gpu":"NVIDIA A100-SXM4-40GB"},lambda q,s,c:dict(status="ok",answer=str(q)),question_ids=ids,max_new=12)
        dbraw=(dbdir/"cycle.sqlite3").read_bytes()
        rows=list(pilot.committed(dbdir).values())
        dsha,d64=pilot.pack(dbraw)
        rsha,r64=pilot.pack(json.dumps(rows,ensure_ascii=False).encode())
        outputs=[{"output_type":"stream","name":"stdout","text":[f"P48_ROWS {run} {rsha} {r64}\n",f"P48_CHECK {run} 12 {dsha} {d64}\n"]}]
        nb=self.root/"remote.ipynb"
        nb.write_text(json.dumps({"cells":[{"id":"part","outputs":outputs}]}))
        recovered=self.root/"host"
        self.assertEqual(pilot_notebook.collect(nb,recovered)[0][run],12)
        self.assertEqual(pilot_notebook.collect(nb,recovered)[0][run],12)
        ck=next((recovered/run/"checkpoints").glob("*.sqlite3"))
        self.assertEqual(ck.read_bytes(),dbraw)
        pilot_notebook.build(self.root/"next.ipynb","A100",checkpoint=ck)
        with self.assertRaises(ValueError):
            pilot_notebook.build(self.root/"bad.ipynb","L4",checkpoint=ck)
        with self.assertRaises(ValueError):
            pilot_notebook.unpack("0"*64,d64)
        with self.assertRaises(ValueError):
            pilot_notebook.keep(ck,b"changed")

    def test_throughput_counts_each_batch_once(self):
        rows={i:dict(boot="vm",batch_ids=[1,2],batch_seconds=4,generated_tokens=12+i,
                     peak_allocated_bytes=1024**3,peak_reserved_bytes=2*1024**3,at_limit=False,answer="답") for i in (1,2)}
        result=summarize.metrics(rows,9.)
        self.assertEqual(result["seconds"],4)
        self.assertEqual(result["output_tokens"],27)
        self.assertEqual(result["questions_per_hour"],1800.)
        self.assertEqual(result["cu_per_question"],.005)
        del rows[1]
        with self.assertRaises(ValueError):
            summarize.metrics(rows,9.)

    def test_per_question_sampler_is_independent_of_batch_order(self):
        try:
            import torch
            import transformers
        except ImportError:
            self.skipTest("The GPU environment or a local torch/transformers environment runs this test")
        settings=dict(seed_base=42,temperature=.7,top_k=20,top_p=.8)
        qs=[15,37,44,92]
        scores=torch.randn(4,65,generator=torch.Generator().manual_seed(58))
        batched=pilot.RowSampler(qs,settings,"cpu")
        singles=[pilot.RowSampler([q],settings,"cpu") for q in qs]
        for _ in range(4):
            batch=batched(None,scores).argmax(dim=-1).tolist()
            self.assertEqual(batch,[s(None,scores[i:i+1]).argmax().item() for i,s in enumerate(singles)])


if __name__=="__main__":
    unittest.main()
