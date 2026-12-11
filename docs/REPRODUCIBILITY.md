This documents records the reproducibility results of the project GitHub repo on Prakhar Mishra (26z3000007)'s device.
## CHANGES
### Updated requirements.txt
- Updated requirements.txt to add 'gradio' as one of the packages.
- Commit hash: da552aca657ac7dd23948ce015880d9a162923eb
- Output of `git log -1`:
```powershell
commit da552aca657ac7dd23948ce015880d9a162923eb (HEAD -> main)
Author: Prakhar Mishra <prakharmishra2002@gmail.com>
Date:   Sat Dec 12 02:34:57 2026 +1100

    edited requirements.txt to include gradio
```
## Reproducibility Results
### Generating masks + overlay
The below images show that the demo opens and runs successfully on http://localhost:7860, and that all 9 combinations produce a mask + overlay.
#### Batch-1

![[Pasted image 20261212025721.png]]
#### Batch-2

![[Pasted image 20261212025750.png]]
#### Batch-3

![[Pasted image 20261212025916.png]]

Results:

| Model/Tile  | WHU tile | Inria tile | Mass tile |
| ----------- | -------- | ---------- | --------- |
| WHU model   | 30.22%   | 32.02%     | 52.49%    |
| Inria model | 31.35%   | 34.63%     | 1.82%     |
| Mass model  | 14.49%   | 18.33%     | 31.14%    |
### Sanity Gate Results
Following are the contents of `training/extra_tests/sanity_gate.txt`:
```
SANITY GATE — plain IoU at threshold 0.5 vs identity matrix (seed-42 reference)

All 9 seed-42 pairs match the reference at 4 decimals. Seeds 43/44 are seed repeats;
their values are recorded (not expected to equal seed 42).

inria->whu seed 42: 0.7313001586 (seed-42 reference 0.7313) [MATCH]
inria->inria seed 42: 0.7394216447 (seed-42 reference 0.7394) [MATCH]
inria->mass seed 42: 0.3082853232 (seed-42 reference 0.3083) [MATCH]
inria->whu seed 43: 0.7277130432 (seed-42 reference 0.7313)
inria->inria seed 43: 0.7383622578 (seed-42 reference 0.7394)
inria->mass seed 43: 0.2858124289 (seed-42 reference 0.3083)
inria->whu seed 44: 0.7333532565 (seed-42 reference 0.7313)
inria->inria seed 44: 0.7378048802 (seed-42 reference 0.7394)
inria->mass seed 44: 0.2896946713 (seed-42 reference 0.3083)
mass->whu seed 42: 0.5669660884 (seed-42 reference 0.5670) [MATCH]
mass->inria seed 42: 0.1952001059 (seed-42 reference 0.1952) [MATCH]
mass->mass seed 42: 0.6866227392 (seed-42 reference 0.6866) [MATCH]
mass->whu seed 43: 0.5396735304 (seed-42 reference 0.5670)
mass->inria seed 43: 0.2145722263 (seed-42 reference 0.1952)
mass->mass seed 43: 0.6864008073 (seed-42 reference 0.6866)
mass->whu seed 44: 0.5378311953 (seed-42 reference 0.5670)
mass->inria seed 44: 0.3095700818 (seed-42 reference 0.1952)
mass->mass seed 44: 0.6794723160 (seed-42 reference 0.6866)
whu->whu seed 42: 0.8782566365 (seed-42 reference 0.8783) [MATCH]
whu->inria seed 42: 0.4021628808 (seed-42 reference 0.4022) [MATCH]
whu->mass seed 42: 0.3697939538 (seed-42 reference 0.3698) [MATCH]
whu->whu seed 43: 0.8785948953 (seed-42 reference 0.8783)
whu->inria seed 43: 0.3737250338 (seed-42 reference 0.4022)
whu->mass seed 43: 0.3752057719 (seed-42 reference 0.3698)
whu->whu seed 44: 0.8619522293 (seed-42 reference 0.8783)
whu->inria seed 44: 0.3676756045 (seed-42 reference 0.4022)
whu->mass seed 44: 0.3750060662 (seed-42 reference 0.3698)

GATE PASSED — 9/9 seed-42 checks OK.

```
As can be seen, all the tests passed successfully.

### Tuned Test IoU Matrix
![[Pasted image 20261212031414.png]]
It matches the one in README.md .
### Checking training/factor_isolation/tables/rtd_matrix.md
```
| train\test | whu | inria | mass |
|---|---|---|---|
| whu | 0.00 | 54.21 | 57.89 |
| inria | 1.10 | 0.00 | 58.31 |
| mass | 17.43 | 71.57 | 0.00 |

```
All values are non-negative as expected.

