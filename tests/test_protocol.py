import json
import runpy
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import SimpleITK as sitk

from gct_pipeline.data.cases import SEQ
from gct_pipeline.paths import ROOT
from gct_pipeline.radiomics import features


class ProtocolTest(unittest.TestCase):
    def test_extraction(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            grids = np.indices((24, 24, 24))
            mask = (np.square(grids - 12).sum(axis=0) < 49).astype(np.uint8)
            sitk.WriteImage(sitk.GetImageFromArray(mask), str(root / "mask.nii.gz"))
            row = dict(id="s1", cohort="development", diagnosis="other", manual="mask.nii.gz")
            rng = np.random.default_rng(42)
            for seq in SEQ:
                row[seq] = seq + ".nii.gz"
                image = sitk.GetImageFromArray(rng.normal(size=mask.shape).astype(np.float32))
                sitk.WriteImage(image, str(root / row[seq]))
            pd.DataFrame([row]).to_csv(root / "cases.csv", index=False)
            args = ["features", str(root / "cases.csv"), "manual", str(root / "x.csv"),
                    "--scale", "1", "@" + str(ROOT / "protocols/radiomics_32bins.args")]
            actual = []
            factory = features.extractor

            def capture(*params):
                instance = factory(*params)
                actual.append(instance.settings["binCount"])
                return instance

            with patch.object(sys, "argv", args), patch.object(features, "extractor", side_effect=capture):
                features.main()
            self.assertEqual(actual, [32])
            settings = json.loads((root / "x.json").read_text())
            self.assertEqual((settings["bins"], settings["width"], settings["scale"]), (32, None, 1))
            data = pd.read_csv(root / "x.csv").set_index("id")
            self.assertEqual(data.shape, (1, 4892))
            for seq in SEQ:
                self.assertEqual(sum(c.startswith(seq + "__") for c in data), 1223)

    def test_suite_arguments(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = ["suite", "cases.csv", str(Path(tmp) / "study"), "--scale", "1",
                    "@" + str(ROOT / "protocols/radiomics_32bins.args")]
            with patch.object(sys, "argv", args), patch("subprocess.run") as launch:
                runpy.run_module("gct_pipeline.workflows.suite", run_name="__main__")
            calls = [call.args[0] for call in launch.call_args_list]
            studies = [cmd for cmd in calls if "gct_pipeline.modeling.study" in cmd]
            self.assertEqual(len(studies), 14)
            for cmd in studies:
                self.assertEqual(cmd[cmd.index("--bins") + 1], "32")
                self.assertNotIn("--width", cmd)


if __name__ == "__main__":
    unittest.main()
