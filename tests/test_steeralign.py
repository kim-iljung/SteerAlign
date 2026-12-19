"""CPU checks for the distributed checkpoint, pose selection and RMSD."""

import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdMolAlign
import torch

from models.epsnet.diffusion import DiffAlign
from steeralign_single import DEFAULT_CHECKPOINT, query_topology, rank_poses
from utils.checkpoint_metadata import load_diffalign_checkpoint, load_model_weights
from utils.chem import receptor_frame_rmsd
from vinasf_torch import VinaSFTorch


ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples" / "disco_highlight"
QUERY = EXAMPLE / "query_3B24_ChI.sdf"


class CheckpointTests(unittest.TestCase):
    def test_release_weights(self):
        self.assertEqual(
            hashlib.sha256(DEFAULT_CHECKPOINT.read_bytes()).hexdigest(),
            "83c5e5fc1585bc93c6f5896ec8f039fb938c8bf8b068ecaa07c81a3ae9bd1bd1",
        )
        model, info = load_diffalign_checkpoint(DEFAULT_CHECKPOINT)
        self.assertEqual((info["completed_epochs"], info["global_step"]), (250, 499500))
        self.assertEqual((model.prediction_target, model.num_timesteps), ("x0", 32))
        raw = torch.load(DEFAULT_CHECKPOINT, weights_only=True, map_location="cpu")
        expected = raw["state_dict"]
        self.assertEqual(set(model.state_dict()), set(expected))
        for name, value in model.state_dict().items():
            self.assertTrue(torch.equal(value, expected[name]), name)
        del expected[next(iter(dict(model.named_parameters())))]
        with self.assertRaisesRegex(ValueError, "missing weights"):
            load_model_weights(model, raw)

    def test_legacy_target(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "untagged.pt"
            torch.save(DiffAlign(prediction_target="delta").state_dict(), path)
            model, _ = load_diffalign_checkpoint(path)
            self.assertEqual(model.prediction_target, "delta")
            with self.assertRaisesRegex(ValueError, "target"):
                load_diffalign_checkpoint(path, prediction_target="x0")


class PoseTests(unittest.TestCase):
    def setUp(self):
        self.ref = Chem.SDMolSupplier(str(QUERY))[0]

    def test_query_conformer_is_zero(self):
        query = query_topology(QUERY)
        self.assertEqual(Chem.MolToSmiles(query), Chem.MolToSmiles(self.ref))
        self.assertFalse(query.GetConformer().GetPositions().any())

    def test_translated_pose_is_not_fitted(self):
        probe = Chem.Mol(self.ref)
        conf = probe.GetConformer()
        for idx, xyz in enumerate(conf.GetPositions()):
            conf.SetAtomPosition(idx, xyz + np.array([3., 4., 0.]))
        before = conf.GetPositions().copy()
        self.assertAlmostEqual(receptor_frame_rmsd(probe, self.ref), 5.)
        np.testing.assert_array_equal(before, conf.GetPositions())

    def test_atom_order_and_hydrogens_do_not_change_rmsd(self):
        order = list(reversed(range(self.ref.GetNumAtoms())))
        probe = Chem.AddHs(Chem.RenumberAtoms(self.ref, order), addCoords=True)
        self.assertAlmostEqual(receptor_frame_rmsd(probe, self.ref), 0.)

    def test_different_size_is_not_a_substructure_comparison(self):
        with self.assertRaises(ValueError):
            receptor_frame_rmsd(Chem.MolFromSmiles("CC"), self.ref)

    def test_ranking_uses_energy_then_generation_order(self):
        poses = [Chem.Mol(self.ref) for _ in range(3)]
        with patch.object(VinaSFTorch, "score", return_value=torch.tensor([-1., -2., -2.])):
            selected = rank_poses(poses, self.ref, torch.device("cpu"))
        self.assertEqual(selected, 1)
        self.assertEqual([m.GetIntProp("VinaSF_Rank") for m in poses], [3, 1, 2])

    def test_single_pose_skips_scoring(self):
        with patch.object(VinaSFTorch, "from_rdkit") as scorer:
            self.assertEqual(rank_poses([self.ref], self.ref, torch.device("cpu")), 0)
            scorer.assert_not_called()


class ExampleTests(unittest.TestCase):
    def test_example(self):
        with tempfile.TemporaryDirectory() as tmp:
            env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OUT_DIR=tmp, NUM_SAMPLES="20",
                       PATH=str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"])
            env.pop("CHECKPOINT", None)
            subprocess.run([ROOT / "run_example.sh"], check=True, env=env, cwd=tmp)
            out = Path(tmp)
            poses = list(Chem.SDMolSupplier(str(out / "steeralign_poses.sdf")))
            selected = list(Chem.SDMolSupplier(str(out / "selected.sdf")))
            self.assertEqual(len(poses), 20)
            self.assertEqual(len(selected), 1)
            ref = Chem.SDMolSupplier(str(QUERY))[0]
            scores = [float(m.GetProp("VinaSF_Energy")) for m in poses]
            self.assertTrue(np.isfinite(scores).all())
            ranking = sorted(range(len(poses)), key=scores.__getitem__)
            for rank, idx in enumerate(ranking, 1):
                pose = poses[idx]
                self.assertEqual(int(pose.GetProp("VinaSF_Rank")), rank)
                self.assertEqual(int(pose.GetProp("Pose_ID")), idx + 1)
                self.assertEqual(pose.GetProp("Prediction_Target"), "x0")
                self.assertEqual(pose.GetProp("Use_Self_Condition"), "0")
                self.assertEqual(pose.GetProp("Use_Harmonic_Prior"), "0")
                self.assertEqual(pose.GetProp("Vina_Update_Mode"), "se3_torsion")
                self.assertAlmostEqual(
                    float(pose.GetProp("RMSD_to_GroundTruth")), rdMolAlign.CalcRMS(pose, ref), places=6,
                )
            self.assertEqual(int(selected[0].GetProp("Pose_ID")), ranking[0] + 1)
            np.testing.assert_array_equal(
                selected[0].GetConformer().GetPositions(), poses[ranking[0]].GetConformer().GetPositions()
            )
