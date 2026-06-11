# Example Inputs

Place local inputs here if you want to run the command exactly as written below:

- `query.sdf`
- `reference.sdf`
- `receptor.pdb`
- use `../../checkpoints/steeralign_1370.pt`, or pass another checkpoint

```bash
python ../steeralign_single.py \
  --query query.sdf \
  --reference reference.sdf \
  --receptor receptor.pdb \
  --checkpoint ../../checkpoints/steeralign_1370.pt \
  --out-dir aligned_output
```

Most input structures are not committed by default because SDF/PDB files are often benchmark data or generated outputs. The repository includes one small DISCO example and one reference checkpoint.
