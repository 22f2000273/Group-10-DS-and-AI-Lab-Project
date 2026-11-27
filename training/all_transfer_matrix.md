# All trained configurations x all test sets

Every completed run with a results.json. Rows are trained models, columns are
test datasets. RTD = percentage of the model's own in-domain test IoU lost on
another dataset. Models marked INVALID used the buggy focal loss and are kept
only for traceability.

| run | experiment | train | arch/loss/opt | lr / wd | seed | WHU | Inria | Mass | RTD→WHU | RTD→Inria | RTD→Mass | status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline/unet_inria_seed42 | m4 | inria | unet/bce_dice/adamw | 0.001 / 0.0001 | 42 | 0.6968 | 0.7169 | 0.3052 | 2.79 | 0.00 | 57.42 | DONE |
| baseline/unet_mass_seed42 | m4 | mass | unet/bce_dice/adamw | 0.001 / 0.0001 | 42 | 0.5687 | 0.1995 | 0.6665 | 14.67 | 70.07 | 0.00 | DONE |
| baseline/unet_whu_seed42 | m4 | whu | unet/bce_dice/adamw | 0.001 / 0.0001 | 42 | 0.8624 | 0.3677 | 0.3959 | 0.00 | 57.36 | 54.10 | DONE |
| equal_budget/unet_inria_steps3450 | m4 | inria | unet/bce_dice/adamw | 0.001 / 0.0001 | 42 | 0.5782 | 0.6314 | 0.3411 | 8.43 | 0.00 | 45.98 | DONE |
| equal_budget/unet_whu_steps3450 | m4 | whu | unet/bce_dice/adamw | 0.001 / 0.0001 | 42 | 0.8015 | 0.2453 | 0.3279 | 0.00 | 69.40 | 59.09 | DONE |
| hpo/extra_sgd3e4_mass | m4hpo | mass | unet/bce_dice/sgd | 0.0003 / 0.0001 | 42 | 0.3968 | 0.1222 | 0.4787 | 17.09 | 74.46 | 0.00 | DONE |
| hpo/extra_sgd3e4_whu | m4hpo | whu | unet/bce_dice/sgd | 0.0003 / 0.0001 | 42 | 0.8314 | 0.3516 | 0.3483 | 0.00 | 57.71 | 58.11 | DONE |
| hpo/phase1_inria_lr3e3 | m4hpo | inria | unet/bce_dice/adamw | 0.003 / 0.0001 | 42 | 0.5745 | 0.5486 | 0.2629 | -4.70 | 0.00 | 52.09 | DONE |
| hpo/phase1_inria_lr3e4 | m4hpo | inria | unet/bce_dice/adamw | 0.0003 / 0.0001 | 42 | 0.6690 | 0.7339 | 0.3797 | 8.84 | 0.00 | 48.26 | DONE |
| hpo/phase1_mass_lr3e3 | m4hpo | mass | unet/bce_dice/adamw | 0.003 / 0.0001 | 42 | 0.5194 | 0.1914 | 0.6326 | 17.90 | 69.74 | 0.00 | DONE |
| hpo/phase1_mass_lr3e4 | m4hpo | mass | unet/bce_dice/adamw | 0.0003 / 0.0001 | 42 | 0.5670 | 0.1952 | 0.6866 | 17.43 | 71.57 | 0.00 | DONE |
| hpo/phase1_whu_lr3e3 | m4hpo | whu | unet/bce_dice/adamw | 0.003 / 0.0001 | 42 | 0.8615 | 0.3273 | 0.3489 | 0.00 | 62.01 | 59.50 | DONE |
| hpo/phase1_whu_lr3e4 | m4hpo | whu | unet/bce_dice/adamw | 0.0003 / 0.0001 | 42 | 0.8783 | 0.4022 | 0.3698 | 0.00 | 54.21 | 57.89 | DONE |
| hpo/phase2_inria_sgd | m4hpo | inria | unet/bce_dice/sgd | 0.01 / 0.0001 | 42 | 0.7313 | 0.7394 | 0.3083 | 1.10 | 0.00 | 58.31 | DONE |
| hpo/phase2_inria_wd1e2 | m4hpo | inria | unet/bce_dice/adamw | 0.0003 / 0.01 | 42 | 0.7228 | 0.7287 | 0.3547 | 0.81 | 0.00 | 51.33 | DONE |
| hpo/phase2_mass_sgd | m4hpo | mass | unet/bce_dice/sgd | 0.01 / 0.0001 | 42 | 0.5426 | 0.2028 | 0.6734 | 19.43 | 69.88 | 0.00 | DONE |
| hpo/phase2_mass_wd1e2 | m4hpo | mass | unet/bce_dice/adamw | 0.0003 / 0.01 | 42 | 0.5770 | 0.2698 | 0.6886 | 16.20 | 60.82 | 0.00 | DONE |
| hpo/phase2_whu_sgd | m4hpo | whu | unet/bce_dice/sgd | 0.01 / 0.0001 | 42 | 0.8723 | 0.4444 | 0.3817 | 0.00 | 49.06 | 56.24 | DONE |
| hpo/phase2_whu_wd1e2 | m4hpo | whu | unet/bce_dice/adamw | 0.0003 / 0.01 | 42 | 0.8756 | 0.4184 | 0.4037 | 0.00 | 52.21 | 53.89 | DONE |
| hpo/phase3_inria_seed43 | m4hpo | inria | unet/bce_dice/sgd | 0.01 / 0.0001 | 43 | 0.7277 | 0.7384 | 0.2858 | 1.44 | 0.00 | 61.29 | DONE |
| hpo/phase3_inria_seed44 | m4hpo | inria | unet/bce_dice/sgd | 0.01 / 0.0001 | 44 | 0.7334 | 0.7378 | 0.2897 | 0.60 | 0.00 | 60.74 | DONE |
| hpo/phase3_mass_seed43 | m4hpo | mass | unet/bce_dice/adamw | 0.0003 / 0.0001 | 43 | 0.5397 | 0.2146 | 0.6864 | 21.38 | 68.74 | 0.00 | DONE |
| hpo/phase3_mass_seed44 | m4hpo | mass | unet/bce_dice/adamw | 0.0003 / 0.0001 | 44 | 0.5378 | 0.3096 | 0.6795 | 20.85 | 54.44 | 0.00 | DONE |
| hpo/phase3_whu_seed43 | m4hpo | whu | unet/bce_dice/adamw | 0.0003 / 0.0001 | 43 | 0.8786 | 0.3737 | 0.3752 | 0.00 | 57.46 | 57.29 | DONE |
| hpo/phase3_whu_seed44 | m4hpo | whu | unet/bce_dice/adamw | 0.0003 / 0.0001 | 44 | 0.8620 | 0.3677 | 0.3750 | 0.00 | 57.34 | 56.49 | DONE |
| optional/FOCALFIX_inria_seed42 | optional | inria | unet/focal_dice/adamw | 0.001 / 0.0001 | 42 | 0.7102 | 0.6859 | 0.3035 | -3.54 | 0.00 | 55.76 | DONE |
| optional/FOCALFIX_mass_seed42 | optional | mass | unet/focal_dice/adamw | 0.001 / 0.0001 | 42 | 0.5789 | 0.1857 | 0.6683 | 13.38 | 72.21 | 0.00 | DONE |
| optional/FOCALFIX_whu_seed42 | optional | whu | unet/focal_dice/adamw | 0.001 / 0.0001 | 42 | 0.8509 | 0.3262 | 0.3759 | 0.00 | 61.67 | 55.82 | DONE |
| optional/FOCAL_inria_seed42 | optional | inria | unet/focal_dice/adamw | 0.001 / 0.0001 | 42 | 0.4725 | 0.5633 | 0.2738 | 16.11 | 0.00 | 51.39 | INVALID (loss bug) |
| optional/FOCAL_mass_seed42 | optional | mass | unet/focal_dice/adamw | 0.001 / 0.0001 | 42 | 0.4266 | 0.1563 | 0.5279 | 19.19 | 70.40 | 0.00 | INVALID (loss bug) |
| optional/FOCAL_whu_seed42 | optional | whu | unet/focal_dice/adamw | 0.001 / 0.0001 | 42 | 0.6314 | 0.1281 | 0.1699 | 0.00 | 79.72 | 73.10 | INVALID (loss bug) |
| optional/VARIANT_smp_unet_inria_seed42 | optional | inria | smp_unet/bce_dice/adamw | 0.001 / 0.0001 | 42 | 0.6656 | 0.7224 | 0.3246 | 7.87 | 0.00 | 55.07 | DONE |
| optional/VARIANT_smp_unet_mass_seed42 | optional | mass | smp_unet/bce_dice/adamw | 0.001 / 0.0001 | 42 | 0.5960 | 0.2169 | 0.6808 | 12.45 | 68.14 | 0.00 | DONE |
| optional/VARIANT_smp_unet_whu_seed42 | optional | whu | smp_unet/bce_dice/adamw | 0.001 / 0.0001 | 42 | 0.8593 | 0.4229 | 0.3610 | 0.00 | 50.79 | 57.99 | DONE |
| seeds/unet_inria_seed43 | m4 | inria | unet/bce_dice/adamw | 0.001 / 0.0001 | 43 | 0.6971 | 0.7168 | 0.3294 | 2.74 | 0.00 | 54.05 | DONE |
| seeds/unet_inria_seed44 | m4 | inria | unet/bce_dice/adamw | 0.001 / 0.0001 | 44 | 0.6650 | 0.7169 | 0.3499 | 7.24 | 0.00 | 51.19 | DONE |
| seeds/unet_mass_seed43 | m4 | mass | unet/bce_dice/adamw | 0.001 / 0.0001 | 43 | 0.5943 | 0.2090 | 0.6640 | 10.51 | 68.52 | 0.00 | DONE |
| seeds/unet_mass_seed44 | m4 | mass | unet/bce_dice/adamw | 0.001 / 0.0001 | 44 | 0.5728 | 0.2053 | 0.6498 | 11.86 | 68.41 | 0.00 | DONE |
| seeds/unet_whu_seed43 | m4 | whu | unet/bce_dice/adamw | 0.001 / 0.0001 | 43 | 0.8681 | 0.4033 | 0.3847 | 0.00 | 53.54 | 55.68 | DONE |
| seeds/unet_whu_seed44 | m4 | whu | unet/bce_dice/adamw | 0.001 / 0.0001 | 44 | 0.8453 | 0.2757 | 0.3560 | 0.00 | 67.39 | 57.89 | DONE |
| subset/dry_run_subset_test | m4 | whu | unet/bce_dice/adam | 0.001 / 0.0 | 0 | 0.0010 | 0.0036 | 0.0000 | 0.00 | -270.81 | 97.97 | DONE |
| subset/unet_inria_subset548_s1 | m4 | inria | unet/bce_dice/adamw | 0.001 / 0.0001 | 42 | 0.5314 | 0.6078 | 0.2913 | 12.58 | 0.00 | 52.07 | DONE |
| subset/unet_inria_subset548_s2 | m4 | inria | unet/bce_dice/adamw | 0.001 / 0.0001 | 42 | 0.4318 | 0.5580 | 0.2624 | 22.62 | 0.00 | 52.98 | DONE |
| subset/unet_inria_subset548_s3 | m4 | inria | unet/bce_dice/adamw | 0.001 / 0.0001 | 42 | 0.5236 | 0.5871 | 0.3093 | 10.81 | 0.00 | 47.32 | DONE |
| subset/unet_whu_subset548_s1 | m4 | whu | unet/bce_dice/adamw | 0.001 / 0.0001 | 42 | 0.7363 | 0.1771 | 0.2669 | 0.00 | 75.94 | 63.75 | DONE |
| subset/unet_whu_subset548_s2 | m4 | whu | unet/bce_dice/adamw | 0.001 / 0.0001 | 42 | 0.8230 | 0.2390 | 0.3679 | 0.00 | 70.97 | 55.30 | DONE |
| subset/unet_whu_subset548_s3 | m4 | whu | unet/bce_dice/adamw | 0.001 / 0.0001 | 42 | 0.8010 | 0.2504 | 0.3234 | 0.00 | 68.74 | 59.63 | DONE |
| hpo/extra_sgd3e4_inria | m4hpo | inria | unet/bce_dice/sgd | 0.0003 / 0.0001 | 42 |  |  |  |  |  |  | STOPPED at epoch 40 — no test evaluation |
