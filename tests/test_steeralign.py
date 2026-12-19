"""CPU checks for the checkpoint, guidance order, pose selection and RMSD."""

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
from torch_geometric.data import Batch

from models.epsnet.diffusion import DiffAlign
from pocket_crop import crop_receptor_to_ligand_residues
from steeralign_single import (
    DEFAULT_CHECKPOINT, load_first_sdf, mol_to_graph_data_obj, prepare_receptor_mol,
    query_topology, rank_poses, shift_mol_positions,
)
from uff_torch import UFFTorch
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


class GuidanceOrderTests(unittest.TestCase):
    def test_sequential_updates(self):
        # Exercise the last two reverse steps with the real scorer and force field.
        model, _ = load_diffalign_checkpoint(DEFAULT_CHECKPOINT)
        model.eval()
        query = query_topology(QUERY)
        template = load_first_sdf(EXAMPLE / "template_4YKY_ChI.sdf")
        receptor = prepare_receptor_mol(EXAMPLE / "template_4YKY_PRO.pdb")
        pocket = crop_receptor_to_ligand_residues(receptor, template, cutoff=6.0)
        center = template.GetConformer().GetPositions().mean(axis=0)
        pocket = shift_mol_positions(pocket, center)
        qb = Batch.from_data_list([mol_to_graph_data_obj(query)])
        rb = Batch.from_data_list([mol_to_graph_data_obj(shift_mol_positions(template, center))])
        events = []

        def record(name, fn):
            def call(*args, **kwargs):
                events.append(name)
                return fn(*args, **kwargs)
            return call

        with (
            patch.object(UFFTorch, "forward", record("U", UFFTorch.forward)),
            patch.object(VinaSFTorch, "score_and_gradient", record("V", VinaSFTorch.score_and_gradient)),
        ):
            for order, block in (("vina_tani_uff", "VVUUU"), ("uff_vina", "UUUVV")):
                for mode in (None, "se3_torsion", "cartesian"):
                    with self.subTest(order=order, mode=mode):
                        events.clear()
                        torch.manual_seed(1)
                        options = {} if mode is None else {"vina_update_mode": mode}
                        coords, _ = model.DDPM_Sampling_Heun_UFF_vina_wo_scheduling(
                            qb, rb, query_mols=[query], pocket_mols=[pocket],
                            x_init=qb.pos, t_start=1, use_self_condition=False,
                            uff_guidance_scale=0.01, uff_inner_steps=3,
                            vina_guidance_scale=0.1, vina_inner_steps=2,
                            guidance_order=order, **options,
                        )
                        self.assertTrue(torch.isfinite(coords).all())
                        self.assertEqual("".join(events), block * 2)
                        trace = model._last_vina_optimizer_trace
                        if mode == "cartesian":
                            self.assertEqual(trace, [])
                        else:
                            self.assertEqual(
                                [(e["reverse_t"], e["inner_iteration"], e["mode"]) for e in trace],
                                [(t, i, "se3_torsion") for t in (1, 0) for i in (0, 1)],
                            )


class ExampleTests(unittest.TestCase):
    def test_example(self):
        with tempfile.TemporaryDirectory() as tmp:
            env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OUT_DIR=tmp, NUM_SAMPLES="20",
                       PATH=str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"])
            env.pop("CHECKPOINT", None)
            env.pop("GUIDANCE_ORDER", None)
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
                self.assertEqual(pose.GetProp("Guidance_Order"), "vina_tani_uff")
                self.assertEqual(pose.GetProp("Vina_Update_Mode"), "se3_torsion")
                self.assertEqual(pose.GetIntProp("Vina_Inner_Steps"), 8)
                self.assertEqual(pose.GetIntProp("UFF_Inner_Steps"), 16)
                self.assertAlmostEqual(
                    float(pose.GetProp("RMSD_to_GroundTruth")), rdMolAlign.CalcRMS(pose, ref), places=6,
                )
            self.assertEqual(int(selected[0].GetProp("Pose_ID")), ranking[0] + 1)
            np.testing.assert_array_equal(
                selected[0].GetConformer().GetPositions(), poses[ranking[0]].GetConformer().GetPositions()
            )
