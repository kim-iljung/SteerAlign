# Example inputs

Run the [included DISCO case](disco_highlight/README.md) from the repository root with `./run_example.sh`.

To use local files from this `examples/` directory, place a query ligand, a template ligand and the template receptor here and run the following command.

```bash
python ../steeralign_single.py \
  --query query.sdf \
  --reference reference.sdf \
  --receptor receptor.pdb \
  --checkpoint ../checkpoints/steeralign_250.pt \
  --out-dir aligned_output
```

The template ligand and receptor must share a coordinate frame. Add `--ground-truth query_crystal.sdf` only when the query crystal pose is in that frame. See [pocket-frame RMSD](../README.md#pocket-frame-rmsd) for the measurement convention.
