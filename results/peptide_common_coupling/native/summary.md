# Native PepDFM common-coupling benchmark

Partial until progress.json reports complete. No paired-outcome significance is inferred from common seed labels.
All reference records come from the checksum-verified official splits. Peptide γ is selected on validation, not inherited from DNA.

## validation_unguided_K16

| Method | Hit (%) | Valid (%) | Diversity | Outside 2-mer JS | Target-overlapping 2-mer JS | ms/sequence |
|---|---:|---:|---:|---:|---:|---:|
| unguided | 0.00 | 100.00 | 0.9407 | 0.02229 | 0.04220 | 1.01 |

## validation_gamma_K16

| Method | Hit (%) | Valid (%) | Diversity | Outside 2-mer JS | Target-overlapping 2-mer JS | ms/sequence |
|---|---:|---:|---:|---:|---:|---:|
| independent_gamma_0 | 0.00 | 100.00 | 0.9402 | 0.02418 | 0.04541 | 0.80 |
| independent_gamma_10 | 0.00 | 100.00 | 0.9402 | 0.02418 | 0.04541 | 0.80 |
| independent_gamma_100 | 0.13 | 100.00 | 0.9402 | 0.02415 | 0.04536 | 0.80 |
| independent_gamma_1000 | 0.91 | 100.00 | 0.9402 | 0.02409 | 0.04558 | 0.81 |
| independent_gamma_10000 | 9.83 | 100.00 | 0.9377 | 0.02398 | 0.05871 | 0.81 |
| independent_gamma_100000 | 50.52 | 100.00 | 0.8829 | 0.02461 | 0.21082 | 0.81 |
| independent_gamma_1000000 | 89.97 | 100.00 | 0.7814 | 0.02494 | 0.50514 | 0.80 |
| independent_gamma_10000000 | 97.79 | 100.00 | 0.7573 | 0.02525 | 0.59526 | 0.81 |
| joint_gamma_0 | 0.00 | 100.00 | 0.9402 | 0.02418 | 0.04541 | 0.81 |
| joint_gamma_10 | 0.00 | 100.00 | 0.9402 | 0.02418 | 0.04541 | 0.81 |
| joint_gamma_100 | 0.13 | 100.00 | 0.9402 | 0.02414 | 0.04543 | 0.81 |
| joint_gamma_1000 | 1.11 | 100.00 | 0.9401 | 0.02407 | 0.04570 | 0.81 |
| joint_gamma_10000 | 10.94 | 100.00 | 0.9373 | 0.02357 | 0.06175 | 0.81 |
| joint_gamma_100000 | 52.21 | 100.00 | 0.8857 | 0.02427 | 0.20735 | 0.81 |
| joint_gamma_1000000 | 89.91 | 100.00 | 0.7862 | 0.02529 | 0.48887 | 0.81 |
| joint_gamma_10000000 | 98.18 | 100.00 | 0.7580 | 0.02535 | 0.59367 | 0.81 |
| common_gamma_0 | 0.46 | 100.00 | 0.9408 | 0.02291 | 0.04238 | 0.90 |
| common_gamma_10 | 0.46 | 100.00 | 0.9408 | 0.02291 | 0.04239 | 0.90 |
| common_gamma_100 | 0.52 | 100.00 | 0.9408 | 0.02287 | 0.04230 | 0.91 |
| common_gamma_1000 | 2.21 | 100.00 | 0.9407 | 0.02295 | 0.04390 | 0.90 |
| common_gamma_10000 | 10.68 | 100.00 | 0.9384 | 0.02318 | 0.05763 | 0.90 |
| common_gamma_100000 | 51.30 | 100.00 | 0.8905 | 0.02355 | 0.19487 | 0.91 |
| common_gamma_1000000 | 88.02 | 100.00 | 0.7926 | 0.02402 | 0.46433 | 0.91 |
| common_gamma_10000000 | 97.46 | 100.00 | 0.7607 | 0.02397 | 0.58119 | 0.91 |

## validation_ablation_K16

| Method | Hit (%) | Valid (%) | Diversity | Outside 2-mer JS | Target-overlapping 2-mer JS | ms/sequence |
|---|---:|---:|---:|---:|---:|---:|
| unguided | 0.00 | 100.00 | 0.9407 | 0.02229 | 0.04220 | 1.01 |
| overwrite | 100.00 | 100.00 | 0.7521 | 0.02229 | 0.61855 | 1.01 |
| clamp | 100.00 | 100.00 | 0.7520 | 0.02468 | 0.61883 | 0.83 |
| independent_independent | 9.83 | 100.00 | 0.9377 | 0.02398 | 0.05871 | 0.85 |
| independent_joint | 10.94 | 100.00 | 0.9373 | 0.02357 | 0.06175 | 0.84 |
| independent_common | 10.68 | 100.00 | 0.9384 | 0.02318 | 0.05763 | 0.93 |
| shared_independent | 6.51 | 100.00 | 0.9383 | 0.02297 | 0.05351 | 0.85 |
| shared_joint | 6.90 | 100.00 | 0.9390 | 0.02271 | 0.05179 | 0.85 |
| shared_common | 12.50 | 100.00 | 0.9379 | 0.02336 | 0.05920 | 0.94 |
| stratified_independent | 10.16 | 100.00 | 0.9376 | 0.02375 | 0.05833 | 0.87 |
| stratified_joint | 11.00 | 100.00 | 0.9376 | 0.02394 | 0.05655 | 0.86 |
| stratified_common | 11.46 | 100.00 | 0.9377 | 0.02350 | 0.05870 | 0.96 |

## validation_unguided_K32

| Method | Hit (%) | Valid (%) | Diversity | Outside 2-mer JS | Target-overlapping 2-mer JS | ms/sequence |
|---|---:|---:|---:|---:|---:|---:|
| unguided | 0.00 | 100.00 | 0.9394 | 0.02437 | 0.04238 | 1.70 |

## validation_gamma_K32

| Method | Hit (%) | Valid (%) | Diversity | Outside 2-mer JS | Target-overlapping 2-mer JS | ms/sequence |
|---|---:|---:|---:|---:|---:|---:|
| independent_gamma_0 | 0.00 | 100.00 | 0.9391 | 0.02405 | 0.04434 | 1.72 |
| independent_gamma_10 | 0.00 | 100.00 | 0.9391 | 0.02405 | 0.04434 | 1.74 |
| independent_gamma_100 | 0.00 | 100.00 | 0.9392 | 0.02407 | 0.04440 | 1.74 |
| independent_gamma_1000 | 1.30 | 100.00 | 0.9391 | 0.02404 | 0.04487 | 1.73 |
| independent_gamma_10000 | 10.29 | 100.00 | 0.9365 | 0.02424 | 0.05872 | 1.74 |
| independent_gamma_100000 | 54.17 | 100.00 | 0.8798 | 0.02449 | 0.22113 | 1.75 |
| independent_gamma_1000000 | 90.36 | 100.00 | 0.7834 | 0.02495 | 0.49552 | 1.74 |
| independent_gamma_10000000 | 98.44 | 100.00 | 0.7559 | 0.02552 | 0.60020 | 1.76 |
| joint_gamma_0 | 0.00 | 100.00 | 0.9391 | 0.02405 | 0.04434 | 1.75 |
| joint_gamma_10 | 0.00 | 100.00 | 0.9391 | 0.02405 | 0.04434 | 1.76 |
| joint_gamma_100 | 0.07 | 100.00 | 0.9391 | 0.02401 | 0.04445 | 1.78 |
| joint_gamma_1000 | 1.11 | 100.00 | 0.9390 | 0.02404 | 0.04536 | 1.77 |
| joint_gamma_10000 | 11.91 | 100.00 | 0.9359 | 0.02389 | 0.06145 | 1.77 |
| joint_gamma_100000 | 53.26 | 100.00 | 0.8838 | 0.02458 | 0.21075 | 1.77 |
| joint_gamma_1000000 | 90.10 | 100.00 | 0.7846 | 0.02548 | 0.49161 | 1.78 |
| joint_gamma_10000000 | 98.11 | 100.00 | 0.7573 | 0.02554 | 0.59485 | 1.80 |
| common_gamma_0 | 0.26 | 100.00 | 0.9392 | 0.02278 | 0.04026 | 1.93 |
| common_gamma_10 | 0.26 | 100.00 | 0.9392 | 0.02278 | 0.04029 | 1.95 |
| common_gamma_100 | 0.33 | 100.00 | 0.9391 | 0.02280 | 0.04040 | 1.96 |
| common_gamma_1000 | 1.50 | 100.00 | 0.9391 | 0.02283 | 0.04094 | 1.93 |
| common_gamma_10000 | 11.00 | 100.00 | 0.9370 | 0.02311 | 0.05496 | 1.95 |
| common_gamma_100000 | 53.91 | 100.00 | 0.8843 | 0.02327 | 0.20773 | 1.97 |
| common_gamma_1000000 | 90.04 | 100.00 | 0.7857 | 0.02401 | 0.48079 | 1.96 |
| common_gamma_10000000 | 98.11 | 100.00 | 0.7573 | 0.02393 | 0.59010 | 1.96 |

## validation_ablation_K32

| Method | Hit (%) | Valid (%) | Diversity | Outside 2-mer JS | Target-overlapping 2-mer JS | ms/sequence |
|---|---:|---:|---:|---:|---:|---:|
| unguided | 0.00 | 100.00 | 0.9394 | 0.02437 | 0.04238 | 1.70 |
| overwrite | 100.00 | 100.00 | 0.7510 | 0.02437 | 0.61996 | 1.70 |
| clamp | 100.00 | 100.00 | 0.7506 | 0.02698 | 0.62002 | 1.81 |
| independent_independent | 10.29 | 100.00 | 0.9365 | 0.02424 | 0.05872 | 1.83 |
| independent_joint | 11.91 | 100.00 | 0.9359 | 0.02389 | 0.06145 | 1.83 |
| independent_common | 11.00 | 100.00 | 0.9370 | 0.02311 | 0.05496 | 1.97 |
| shared_independent | 10.16 | 100.00 | 0.9368 | 0.02399 | 0.06107 | 1.82 |
| shared_joint | 7.94 | 100.00 | 0.9387 | 0.02357 | 0.05368 | 1.85 |
| shared_common | 9.83 | 100.00 | 0.9387 | 0.02408 | 0.04917 | 2.01 |
| stratified_independent | 9.51 | 100.00 | 0.9375 | 0.02427 | 0.05487 | 1.83 |
| stratified_joint | 10.61 | 100.00 | 0.9371 | 0.02441 | 0.05799 | 1.86 |
| stratified_common | 11.13 | 100.00 | 0.9367 | 0.02302 | 0.05838 | 2.04 |

## validation_unguided_K100

| Method | Hit (%) | Valid (%) | Diversity | Outside 2-mer JS | Target-overlapping 2-mer JS | ms/sequence |
|---|---:|---:|---:|---:|---:|---:|
| unguided | 0.00 | 100.00 | 0.9394 | 0.02548 | 0.04104 | 5.75 |

## validation_gamma_K100

| Method | Hit (%) | Valid (%) | Diversity | Outside 2-mer JS | Target-overlapping 2-mer JS | ms/sequence |
|---|---:|---:|---:|---:|---:|---:|
| independent_gamma_0 | 0.00 | 100.00 | 0.9388 | 0.02313 | 0.04141 | 5.77 |
| independent_gamma_10 | 0.00 | 100.00 | 0.9388 | 0.02313 | 0.04139 | 5.84 |
| independent_gamma_100 | 0.07 | 100.00 | 0.9388 | 0.02319 | 0.04144 | 5.85 |
| independent_gamma_1000 | 1.04 | 100.00 | 0.9387 | 0.02315 | 0.04195 | 5.89 |
| independent_gamma_10000 | 11.52 | 100.00 | 0.9359 | 0.02309 | 0.05718 | 5.89 |
| independent_gamma_100000 | 55.53 | 100.00 | 0.8786 | 0.02451 | 0.21785 | 5.88 |
| independent_gamma_1000000 | 89.91 | 100.00 | 0.7847 | 0.02574 | 0.48459 | 5.89 |
| independent_gamma_10000000 | 97.98 | 100.00 | 0.7575 | 0.02556 | 0.58854 | 5.89 |
| joint_gamma_0 | 0.00 | 100.00 | 0.9388 | 0.02313 | 0.04141 | 5.91 |
| joint_gamma_10 | 0.00 | 100.00 | 0.9388 | 0.02313 | 0.04132 | 5.92 |
| joint_gamma_100 | 0.07 | 100.00 | 0.9388 | 0.02314 | 0.04113 | 5.90 |
| joint_gamma_1000 | 1.11 | 100.00 | 0.9387 | 0.02325 | 0.04154 | 5.92 |
| joint_gamma_10000 | 11.26 | 100.00 | 0.9363 | 0.02335 | 0.05573 | 5.92 |
| joint_gamma_100000 | 54.49 | 100.00 | 0.8808 | 0.02461 | 0.21279 | 5.93 |
| joint_gamma_1000000 | 90.49 | 100.00 | 0.7830 | 0.02536 | 0.48929 | 5.98 |
| joint_gamma_10000000 | 98.57 | 100.00 | 0.7555 | 0.02555 | 0.59625 | 5.94 |
| common_gamma_0 | 0.13 | 100.00 | 0.9392 | 0.02449 | 0.04610 | 6.27 |
| common_gamma_10 | 0.20 | 100.00 | 0.9392 | 0.02449 | 0.04610 | 6.05 |
| common_gamma_100 | 0.20 | 100.00 | 0.9392 | 0.02450 | 0.04620 | 5.93 |
| common_gamma_1000 | 1.43 | 100.00 | 0.9390 | 0.02457 | 0.04613 | 5.92 |
| common_gamma_10000 | 13.02 | 100.00 | 0.9356 | 0.02480 | 0.06385 | 5.87 |
| common_gamma_100000 | 54.49 | 100.00 | 0.8809 | 0.02475 | 0.21737 | 5.91 |
| common_gamma_1000000 | 90.30 | 100.00 | 0.7845 | 0.02539 | 0.48917 | 6.02 |
| common_gamma_10000000 | 98.18 | 100.00 | 0.7574 | 0.02573 | 0.59183 | 5.90 |

## validation_ablation_K100

| Method | Hit (%) | Valid (%) | Diversity | Outside 2-mer JS | Target-overlapping 2-mer JS | ms/sequence |
|---|---:|---:|---:|---:|---:|---:|
| unguided | 0.00 | 100.00 | 0.9394 | 0.02548 | 0.04104 | 5.75 |
| overwrite | 100.00 | 100.00 | 0.7510 | 0.02548 | 0.62059 | 5.75 |
| clamp | 100.00 | 100.00 | 0.7510 | 0.02762 | 0.62077 | 5.36 |
| independent_independent | 11.52 | 100.00 | 0.9359 | 0.02309 | 0.05718 | 5.37 |
| independent_joint | 11.26 | 100.00 | 0.9363 | 0.02335 | 0.05573 | 5.37 |
| independent_common | 13.02 | 100.00 | 0.9356 | 0.02480 | 0.06385 | 5.86 |
| shared_independent | 8.72 | 100.00 | 0.9357 | 0.02419 | 0.05181 | 5.38 |
| shared_joint | 7.29 | 100.00 | 0.9370 | 0.02435 | 0.04726 | 5.33 |
| shared_common | 9.83 | 100.00 | 0.9385 | 0.02172 | 0.05020 | 5.89 |
| stratified_independent | 11.13 | 100.00 | 0.9358 | 0.02426 | 0.05731 | 5.40 |
| stratified_joint | 11.59 | 100.00 | 0.9354 | 0.02385 | 0.05896 | 5.43 |
| stratified_common | 11.85 | 100.00 | 0.9362 | 0.02246 | 0.05917 | 5.98 |

## validation_policy_joint_constant

| Method | Hit (%) | Valid (%) | Diversity | Outside 2-mer JS | Target-overlapping 2-mer JS | ms/sequence |
|---|---:|---:|---:|---:|---:|---:|
| joint_constant_const_0.00 | 10.87 | 100.00 | 0.9369 | 0.02490 | 0.05620 | 1.72 |
| joint_constant_const_0.14 | 9.44 | 100.00 | 0.9375 | 0.02454 | 0.05326 | 1.75 |
| joint_constant_const_0.29 | 8.53 | 100.00 | 0.9379 | 0.02468 | 0.04993 | 1.72 |
| joint_constant_const_0.43 | 8.46 | 100.00 | 0.9381 | 0.02439 | 0.05170 | 1.72 |
| joint_constant_const_0.57 | 8.20 | 100.00 | 0.9380 | 0.02466 | 0.05071 | 1.72 |
| joint_constant_const_0.71 | 8.59 | 100.00 | 0.9379 | 0.02420 | 0.05335 | 1.72 |
| joint_constant_const_0.86 | 7.94 | 100.00 | 0.9383 | 0.02431 | 0.05397 | 1.72 |
| joint_constant_const_1.00 | 7.94 | 100.00 | 0.9387 | 0.02357 | 0.05368 | 1.71 |

## validation_policy_joint_hand_written

| Method | Hit (%) | Valid (%) | Diversity | Outside 2-mer JS | Target-overlapping 2-mer JS | ms/sequence |
|---|---:|---:|---:|---:|---:|---:|
| joint_hand_written_hw_both_halves | 7.88 | 100.00 | 0.9387 | 0.02356 | 0.05356 | 1.72 |
| joint_hand_written_hw_context_delay | 7.42 | 100.00 | 0.9386 | 0.02415 | 0.05344 | 1.76 |
| joint_hand_written_hw_mid_window | 8.14 | 100.00 | 0.9383 | 0.02405 | 0.05223 | 1.71 |
| joint_hand_written_hw_ramp_up | 7.88 | 100.00 | 0.9382 | 0.02402 | 0.05301 | 1.72 |
| joint_hand_written_hw_ramp_down | 8.85 | 100.00 | 0.9378 | 0.02458 | 0.05202 | 1.73 |
| joint_hand_written_hw_mass_gated | 8.46 | 100.00 | 0.9377 | 0.02468 | 0.05042 | 1.73 |
| joint_hand_written_hw_remaining_scaled | 8.59 | 100.00 | 0.9381 | 0.02463 | 0.05112 | 1.72 |
| joint_hand_written_hw_late_rescue | 7.62 | 100.00 | 0.9385 | 0.02368 | 0.05283 | 1.73 |

## validation_policy_joint_searched

| Method | Hit (%) | Valid (%) | Diversity | Outside 2-mer JS | Target-overlapping 2-mer JS | ms/sequence |
|---|---:|---:|---:|---:|---:|---:|
| joint_searched_search_0 | 9.38 | 100.00 | 0.9377 | 0.02462 | 0.05217 | 1.72 |
| joint_searched_search_1 | 7.88 | 100.00 | 0.9387 | 0.02365 | 0.05375 | 1.74 |
| joint_searched_search_2 | 8.27 | 100.00 | 0.9380 | 0.02453 | 0.05061 | 1.72 |
| joint_searched_search_3 | 9.11 | 100.00 | 0.9379 | 0.02466 | 0.05228 | 1.73 |
| joint_searched_search_4 | 8.98 | 100.00 | 0.9378 | 0.02436 | 0.05230 | 1.74 |
| joint_searched_search_5 | 9.44 | 100.00 | 0.9375 | 0.02475 | 0.05188 | 1.74 |
| joint_searched_search_6 | 8.79 | 100.00 | 0.9380 | 0.02463 | 0.05162 | 1.73 |
| joint_searched_search_7 | 8.59 | 100.00 | 0.9382 | 0.02441 | 0.05459 | 1.73 |

## validation_policy_common_constant

| Method | Hit (%) | Valid (%) | Diversity | Outside 2-mer JS | Target-overlapping 2-mer JS | ms/sequence |
|---|---:|---:|---:|---:|---:|---:|
| common_constant_const_0.00 | 11.78 | 100.00 | 0.9368 | 0.02393 | 0.05625 | 1.90 |
| common_constant_const_0.14 | 11.00 | 100.00 | 0.9371 | 0.02331 | 0.05505 | 1.90 |
| common_constant_const_0.29 | 10.22 | 100.00 | 0.9376 | 0.02377 | 0.05456 | 1.92 |
| common_constant_const_0.43 | 8.79 | 100.00 | 0.9381 | 0.02405 | 0.05125 | 1.94 |
| common_constant_const_0.57 | 9.38 | 100.00 | 0.9381 | 0.02426 | 0.05384 | 1.91 |
| common_constant_const_0.71 | 9.77 | 100.00 | 0.9382 | 0.02430 | 0.05369 | 1.90 |
| common_constant_const_0.86 | 9.11 | 100.00 | 0.9386 | 0.02401 | 0.05077 | 1.90 |
| common_constant_const_1.00 | 9.83 | 100.00 | 0.9387 | 0.02408 | 0.04917 | 1.90 |

## validation_policy_common_hand_written

| Method | Hit (%) | Valid (%) | Diversity | Outside 2-mer JS | Target-overlapping 2-mer JS | ms/sequence |
|---|---:|---:|---:|---:|---:|---:|
| common_hand_written_hw_both_halves | 9.90 | 100.00 | 0.9386 | 0.02408 | 0.04912 | 1.95 |
| common_hand_written_hw_context_delay | 9.51 | 100.00 | 0.9384 | 0.02389 | 0.05194 | 2.02 |
| common_hand_written_hw_mid_window | 10.03 | 100.00 | 0.9381 | 0.02387 | 0.05306 | 1.95 |
| common_hand_written_hw_ramp_up | 10.16 | 100.00 | 0.9382 | 0.02425 | 0.05108 | 1.92 |
| common_hand_written_hw_ramp_down | 9.70 | 100.00 | 0.9381 | 0.02406 | 0.05263 | 1.95 |
| common_hand_written_hw_mass_gated | 9.64 | 100.00 | 0.9377 | 0.02358 | 0.05225 | 1.94 |
| common_hand_written_hw_remaining_scaled | 9.77 | 100.00 | 0.9380 | 0.02425 | 0.05508 | 1.94 |
| common_hand_written_hw_late_rescue | 9.64 | 100.00 | 0.9384 | 0.02412 | 0.05063 | 1.95 |

## validation_policy_common_searched

| Method | Hit (%) | Valid (%) | Diversity | Outside 2-mer JS | Target-overlapping 2-mer JS | ms/sequence |
|---|---:|---:|---:|---:|---:|---:|
| common_searched_search_0 | 10.48 | 100.00 | 0.9373 | 0.02372 | 0.05122 | 1.95 |
| common_searched_search_1 | 9.96 | 100.00 | 0.9386 | 0.02412 | 0.04946 | 1.95 |
| common_searched_search_2 | 9.44 | 100.00 | 0.9379 | 0.02390 | 0.05381 | 1.95 |
| common_searched_search_3 | 10.74 | 100.00 | 0.9373 | 0.02331 | 0.05277 | 1.93 |
| common_searched_search_4 | 9.64 | 100.00 | 0.9381 | 0.02428 | 0.05271 | 1.95 |
| common_searched_search_5 | 10.87 | 100.00 | 0.9371 | 0.02339 | 0.05389 | 1.95 |
| common_searched_search_6 | 9.70 | 100.00 | 0.9383 | 0.02386 | 0.05294 | 1.93 |
| common_searched_search_7 | 9.77 | 100.00 | 0.9384 | 0.02418 | 0.05209 | 1.94 |

## test_canonical_K16

| Method | Hit (%) | Valid (%) | Diversity | Outside 2-mer JS | Target-overlapping 2-mer JS | ms/sequence |
|---|---:|---:|---:|---:|---:|---:|
| unguided | 0.00 | 100.00 | 0.9403 | 0.01806 | 0.02862 | 0.85 |
| overwrite | 100.00 | 100.00 | 0.7517 | 0.01806 | 0.61471 | 0.85 |
| clamp | 100.00 | 100.00 | 0.7515 | 0.01928 | 0.61465 | 0.84 |
| independent_independent | 9.41 | 100.00 | 0.9376 | 0.01921 | 0.04376 | 0.85 |
| independent_joint | 10.42 | 100.00 | 0.9376 | 0.01926 | 0.04376 | 0.85 |
| independent_common | 12.76 | 99.97 | 0.9371 | 0.01898 | 0.04840 | 0.93 |
| shared_independent | 7.13 | 100.00 | 0.9383 | 0.01804 | 0.03893 | 0.85 |
| shared_joint | 7.88 | 100.00 | 0.9391 | 0.01814 | 0.03718 | 0.85 |
| shared_common | 10.35 | 100.00 | 0.9395 | 0.01861 | 0.04426 | 0.93 |
| stratified_independent | 9.96 | 100.00 | 0.9369 | 0.01818 | 0.04464 | 0.85 |
| stratified_joint | 10.90 | 100.00 | 0.9369 | 0.01797 | 0.04544 | 0.85 |
| stratified_common | 11.04 | 100.00 | 0.9379 | 0.01890 | 0.04526 | 0.95 |
| joint_constant_const_0.00 | 9.90 | 100.00 | 0.9378 | 0.01808 | 0.04437 | 0.85 |
| joint_hand_written_hw_ramp_down | 8.33 | 100.00 | 0.9385 | 0.01813 | 0.04020 | 0.86 |
| joint_searched_search_5 | 9.34 | 100.00 | 0.9378 | 0.01805 | 0.04281 | 0.86 |
| common_constant_const_0.00 | 11.30 | 100.00 | 0.9382 | 0.01884 | 0.04544 | 0.95 |
| common_hand_written_hw_ramp_up | 10.29 | 100.00 | 0.9393 | 0.01875 | 0.04487 | 0.99 |
| common_searched_search_5 | 11.17 | 100.00 | 0.9383 | 0.01872 | 0.04414 | 0.98 |

## test_canonical_K32

| Method | Hit (%) | Valid (%) | Diversity | Outside 2-mer JS | Target-overlapping 2-mer JS | ms/sequence |
|---|---:|---:|---:|---:|---:|---:|
| unguided | 0.00 | 100.00 | 0.9395 | 0.01921 | 0.03310 | 1.69 |
| overwrite | 100.00 | 100.00 | 0.7510 | 0.01921 | 0.61391 | 1.69 |
| clamp | 100.00 | 100.00 | 0.7509 | 0.02123 | 0.61391 | 1.70 |
| independent_independent | 9.90 | 100.00 | 0.9375 | 0.01838 | 0.04405 | 1.72 |
| independent_joint | 11.46 | 100.00 | 0.9373 | 0.01848 | 0.04609 | 1.71 |
| independent_common | 12.08 | 100.00 | 0.9364 | 0.01809 | 0.04726 | 1.86 |
| shared_independent | 7.88 | 100.00 | 0.9374 | 0.01894 | 0.04096 | 1.71 |
| shared_joint | 7.29 | 100.00 | 0.9383 | 0.01901 | 0.03822 | 1.71 |
| shared_common | 11.17 | 100.00 | 0.9381 | 0.01828 | 0.04313 | 1.88 |
| stratified_independent | 11.10 | 100.00 | 0.9367 | 0.01887 | 0.04908 | 1.72 |
| stratified_joint | 10.64 | 100.00 | 0.9368 | 0.01898 | 0.04726 | 1.72 |
| stratified_common | 11.10 | 100.00 | 0.9366 | 0.01841 | 0.04642 | 1.90 |
| joint_constant_const_0.00 | 10.19 | 100.00 | 0.9371 | 0.01905 | 0.04604 | 1.71 |
| joint_hand_written_hw_ramp_down | 8.79 | 100.00 | 0.9379 | 0.01841 | 0.04003 | 1.75 |
| joint_searched_search_5 | 9.34 | 100.00 | 0.9375 | 0.01861 | 0.04347 | 1.73 |
| common_constant_const_0.00 | 11.82 | 100.00 | 0.9366 | 0.01782 | 0.04500 | 1.91 |
| common_hand_written_hw_ramp_up | 10.55 | 100.00 | 0.9381 | 0.01812 | 0.04215 | 1.92 |
| common_searched_search_5 | 11.26 | 100.00 | 0.9369 | 0.01792 | 0.04456 | 1.96 |

## test_canonical_K100

| Method | Hit (%) | Valid (%) | Diversity | Outside 2-mer JS | Target-overlapping 2-mer JS | ms/sequence |
|---|---:|---:|---:|---:|---:|---:|
| unguided | 0.00 | 100.00 | 0.9390 | 0.01840 | 0.03141 | 5.30 |
| overwrite | 100.00 | 100.00 | 0.7506 | 0.01840 | 0.61524 | 5.30 |
| clamp | 100.00 | 100.00 | 0.7505 | 0.02013 | 0.61509 | 5.30 |
| independent_independent | 11.72 | 100.00 | 0.9361 | 0.01767 | 0.04410 | 5.30 |
| independent_joint | 11.88 | 100.00 | 0.9361 | 0.01772 | 0.04481 | 5.30 |
| independent_common | 11.62 | 100.00 | 0.9362 | 0.01922 | 0.04833 | 5.76 |
| shared_independent | 9.80 | 100.00 | 0.9367 | 0.01874 | 0.04265 | 5.35 |
| shared_joint | 7.71 | 100.00 | 0.9379 | 0.01883 | 0.03731 | 5.38 |
| shared_common | 11.20 | 100.00 | 0.9380 | 0.01893 | 0.04282 | 5.82 |
| stratified_independent | 12.63 | 100.00 | 0.9355 | 0.01832 | 0.04832 | 5.34 |
| stratified_joint | 12.92 | 100.00 | 0.9353 | 0.01837 | 0.04982 | 5.35 |
| stratified_common | 11.43 | 100.00 | 0.9364 | 0.01935 | 0.04504 | 5.88 |
| joint_constant_const_0.00 | 11.72 | 100.00 | 0.9363 | 0.01860 | 0.04633 | 5.38 |
| joint_hand_written_hw_ramp_down | 9.99 | 100.00 | 0.9373 | 0.01918 | 0.04002 | 5.41 |
| joint_searched_search_5 | 10.97 | 100.00 | 0.9366 | 0.01887 | 0.04487 | 5.42 |
| common_constant_const_0.00 | 12.01 | 100.00 | 0.9363 | 0.01896 | 0.04695 | 5.94 |
| common_hand_written_hw_ramp_up | 10.51 | 100.00 | 0.9381 | 0.01897 | 0.04187 | 5.98 |
| common_searched_search_5 | 10.74 | 100.00 | 0.9372 | 0.01886 | 0.04334 | 6.10 |

## test_transfer_adjacent_pair

| Method | Hit (%) | Valid (%) | Diversity | Outside 2-mer JS | Target-overlapping 2-mer JS | ms/sequence |
|---|---:|---:|---:|---:|---:|---:|
| unguided | 0.10 | 100.00 | 0.9395 | 0.01745 | 0.05199 | 1.70 |
| overwrite | 100.00 | 100.00 | 0.8453 | 0.01745 | 0.75297 | 1.70 |
| clamp | 100.00 | 100.00 | 0.8456 | 0.01859 | 0.75338 | 1.70 |
| independent_independent | 94.69 | 100.00 | 0.8548 | 0.01659 | 0.66453 | 1.71 |
| independent_joint | 94.92 | 100.00 | 0.8548 | 0.01657 | 0.66581 | 1.72 |
| independent_common | 94.95 | 100.00 | 0.8544 | 0.01656 | 0.66589 | 1.87 |
| shared_independent | 86.23 | 100.00 | 0.8687 | 0.01785 | 0.54584 | 1.71 |
| shared_joint | 82.19 | 100.00 | 0.8775 | 0.01809 | 0.49100 | 1.72 |
| shared_common | 81.74 | 100.00 | 0.8780 | 0.01651 | 0.48635 | 1.87 |
| stratified_independent | 95.02 | 100.00 | 0.8539 | 0.01793 | 0.66905 | 1.71 |
| stratified_joint | 95.96 | 100.00 | 0.8524 | 0.01795 | 0.68451 | 1.73 |
| stratified_common | 95.15 | 100.00 | 0.8537 | 0.01619 | 0.67215 | 1.89 |
| joint_constant_const_0.00 | 94.73 | 100.00 | 0.8548 | 0.01779 | 0.66502 | 1.72 |
| joint_hand_written_hw_ramp_down | 90.92 | 100.00 | 0.8620 | 0.01794 | 0.60486 | 1.73 |
| joint_searched_search_5 | 90.49 | 100.00 | 0.8629 | 0.01817 | 0.59930 | 1.73 |
| common_constant_const_0.00 | 94.99 | 100.00 | 0.8545 | 0.01626 | 0.66507 | 1.90 |
| common_hand_written_hw_ramp_up | 83.63 | 100.00 | 0.8748 | 0.01648 | 0.50952 | 1.91 |
| common_searched_search_5 | 90.43 | 100.00 | 0.8629 | 0.01643 | 0.59403 | 1.95 |

## test_transfer_separated_pair

| Method | Hit (%) | Valid (%) | Diversity | Outside 2-mer JS | Target-overlapping 2-mer JS | ms/sequence |
|---|---:|---:|---:|---:|---:|---:|
| unguided | 0.23 | 100.00 | 0.9395 | 0.01780 | 0.04311 | 1.70 |
| overwrite | 100.00 | 100.00 | 0.8452 | 0.01780 | 0.57693 | 1.70 |
| clamp | 100.00 | 100.00 | 0.8451 | 0.01795 | 0.57617 | 1.69 |
| independent_independent | 94.24 | 100.00 | 0.8554 | 0.01775 | 0.48656 | 1.70 |
| independent_joint | 94.73 | 100.00 | 0.8554 | 0.01784 | 0.48629 | 1.71 |
| independent_common | 94.73 | 100.00 | 0.8546 | 0.01847 | 0.49468 | 1.84 |
| shared_independent | 85.74 | 100.00 | 0.8688 | 0.01880 | 0.39448 | 1.72 |
| shared_joint | 82.58 | 100.00 | 0.8768 | 0.01893 | 0.34507 | 1.71 |
| shared_common | 81.71 | 100.00 | 0.8776 | 0.01737 | 0.33956 | 1.85 |
| stratified_independent | 95.35 | 100.00 | 0.8530 | 0.01871 | 0.50905 | 1.72 |
| stratified_joint | 95.87 | 100.00 | 0.8526 | 0.01868 | 0.50879 | 1.72 |
| stratified_common | 95.28 | 100.00 | 0.8535 | 0.01693 | 0.50424 | 1.88 |
| joint_constant_const_0.00 | 95.38 | 100.00 | 0.8537 | 0.01885 | 0.50275 | 1.71 |
| joint_hand_written_hw_ramp_down | 91.34 | 100.00 | 0.8611 | 0.01888 | 0.44789 | 1.72 |
| joint_searched_search_5 | 89.78 | 100.00 | 0.8642 | 0.01886 | 0.42470 | 1.74 |
| common_constant_const_0.00 | 94.63 | 100.00 | 0.8549 | 0.01706 | 0.48890 | 1.89 |
| common_hand_written_hw_ramp_up | 84.41 | 100.00 | 0.8731 | 0.01719 | 0.36870 | 1.91 |
| common_searched_search_5 | 90.17 | 100.00 | 0.8629 | 0.01717 | 0.43155 | 1.94 |

## test_transfer_shift_left

| Method | Hit (%) | Valid (%) | Diversity | Outside 2-mer JS | Target-overlapping 2-mer JS | ms/sequence |
|---|---:|---:|---:|---:|---:|---:|
| unguided | 0.00 | 100.00 | 0.9395 | 0.01864 | 0.03594 | 1.70 |
| overwrite | 100.00 | 100.00 | 0.7511 | 0.01864 | 0.64003 | 1.70 |
| clamp | 100.00 | 100.00 | 0.7510 | 0.01988 | 0.64025 | 1.69 |
| independent_independent | 11.62 | 100.00 | 0.9370 | 0.01824 | 0.05476 | 1.71 |
| independent_joint | 11.56 | 100.00 | 0.9372 | 0.01801 | 0.05420 | 1.70 |
| independent_common | 11.39 | 100.00 | 0.9369 | 0.01829 | 0.05235 | 1.83 |
| shared_independent | 7.29 | 100.00 | 0.9380 | 0.01917 | 0.04754 | 1.70 |
| shared_joint | 7.65 | 100.00 | 0.9386 | 0.01925 | 0.04718 | 1.71 |
| shared_common | 10.68 | 100.00 | 0.9380 | 0.01734 | 0.04777 | 1.87 |
| stratified_independent | 10.38 | 100.00 | 0.9371 | 0.01905 | 0.05330 | 1.72 |
| stratified_joint | 11.07 | 100.00 | 0.9368 | 0.01923 | 0.05449 | 1.72 |
| stratified_common | 10.58 | 100.00 | 0.9366 | 0.01817 | 0.04913 | 1.87 |
| joint_constant_const_0.00 | 10.81 | 100.00 | 0.9370 | 0.01932 | 0.05439 | 1.71 |
| joint_hand_written_hw_ramp_down | 9.41 | 100.00 | 0.9379 | 0.01892 | 0.05274 | 1.72 |
| joint_searched_search_5 | 10.84 | 100.00 | 0.9371 | 0.01917 | 0.05443 | 1.74 |
| common_constant_const_0.00 | 10.77 | 100.00 | 0.9368 | 0.01758 | 0.04987 | 1.89 |
| common_hand_written_hw_ramp_up | 9.93 | 100.00 | 0.9378 | 0.01747 | 0.04713 | 1.92 |
| common_searched_search_5 | 10.09 | 100.00 | 0.9371 | 0.01763 | 0.04929 | 1.95 |

## test_transfer_shift_right

| Method | Hit (%) | Valid (%) | Diversity | Outside 2-mer JS | Target-overlapping 2-mer JS | ms/sequence |
|---|---:|---:|---:|---:|---:|---:|
| unguided | 0.00 | 100.00 | 0.9395 | 0.01947 | 0.03189 | 1.69 |
| overwrite | 100.00 | 100.00 | 0.7510 | 0.01947 | 0.61421 | 1.69 |
| clamp | 100.00 | 100.00 | 0.7507 | 0.02171 | 0.61431 | 1.71 |
| independent_independent | 9.15 | 100.00 | 0.9382 | 0.01818 | 0.04339 | 1.71 |
| independent_joint | 9.86 | 100.00 | 0.9380 | 0.01797 | 0.04497 | 1.70 |
| independent_common | 9.83 | 100.00 | 0.9378 | 0.01840 | 0.04426 | 1.84 |
| shared_independent | 5.99 | 100.00 | 0.9388 | 0.01925 | 0.03835 | 1.70 |
| shared_joint | 6.32 | 100.00 | 0.9393 | 0.01914 | 0.03849 | 1.71 |
| shared_common | 9.57 | 100.00 | 0.9384 | 0.01787 | 0.04368 | 1.86 |
| stratified_independent | 8.76 | 100.00 | 0.9380 | 0.01904 | 0.04156 | 1.71 |
| stratified_joint | 8.72 | 100.00 | 0.9380 | 0.01921 | 0.04228 | 1.72 |
| stratified_common | 8.33 | 100.00 | 0.9375 | 0.01817 | 0.04302 | 1.88 |
| joint_constant_const_0.00 | 9.21 | 100.00 | 0.9379 | 0.01933 | 0.04404 | 1.72 |
| joint_hand_written_hw_ramp_down | 8.07 | 100.00 | 0.9386 | 0.01921 | 0.04178 | 1.73 |
| joint_searched_search_5 | 8.95 | 100.00 | 0.9379 | 0.01941 | 0.04336 | 1.74 |
| common_constant_const_0.00 | 9.11 | 100.00 | 0.9376 | 0.01770 | 0.04517 | 1.89 |
| common_hand_written_hw_ramp_up | 8.89 | 100.00 | 0.9383 | 0.01786 | 0.04247 | 1.91 |
| common_searched_search_5 | 8.07 | 100.00 | 0.9378 | 0.01779 | 0.04341 | 1.96 |

## test_transfer_length10

| Method | Hit (%) | Valid (%) | Diversity | Outside 2-mer JS | Target-overlapping 2-mer JS | ms/sequence |
|---|---:|---:|---:|---:|---:|---:|
| unguided | 0.00 | 100.00 | 0.9393 | 0.04354 | 0.05591 | 1.00 |
| overwrite | 100.00 | 100.00 | 0.5632 | 0.04354 | 0.63766 | 1.00 |
| clamp | 100.00 | 100.00 | 0.5629 | 0.04369 | 0.63862 | 0.99 |
| independent_independent | 7.88 | 100.00 | 0.9363 | 0.04474 | 0.06812 | 1.00 |
| independent_joint | 8.40 | 100.00 | 0.9362 | 0.04505 | 0.06815 | 1.00 |
| independent_common | 9.31 | 100.00 | 0.9366 | 0.04451 | 0.06873 | 1.15 |
| shared_independent | 5.86 | 100.00 | 0.9371 | 0.04365 | 0.06652 | 1.01 |
| shared_joint | 6.35 | 100.00 | 0.9380 | 0.04392 | 0.06603 | 1.01 |
| shared_common | 9.05 | 100.00 | 0.9378 | 0.04592 | 0.06742 | 1.17 |
| stratified_independent | 7.65 | 100.00 | 0.9363 | 0.04392 | 0.06912 | 1.02 |
| stratified_joint | 8.11 | 100.00 | 0.9360 | 0.04374 | 0.06966 | 1.02 |
| stratified_common | 8.20 | 100.00 | 0.9363 | 0.04653 | 0.06713 | 1.20 |
| joint_constant_const_0.00 | 7.88 | 100.00 | 0.9363 | 0.04412 | 0.06795 | 1.02 |
| joint_hand_written_hw_ramp_down | 7.06 | 100.00 | 0.9376 | 0.04325 | 0.06693 | 1.03 |
| joint_searched_search_5 | 7.58 | 100.00 | 0.9364 | 0.04357 | 0.06776 | 1.04 |
| common_constant_const_0.00 | 8.89 | 100.00 | 0.9363 | 0.04778 | 0.06711 | 1.22 |
| common_hand_written_hw_ramp_up | 8.59 | 100.00 | 0.9379 | 0.04646 | 0.06586 | 1.23 |
| common_searched_search_5 | 8.50 | 100.00 | 0.9368 | 0.04786 | 0.06632 | 1.28 |

## test_transfer_length30

| Method | Hit (%) | Valid (%) | Diversity | Outside 2-mer JS | Target-overlapping 2-mer JS | ms/sequence |
|---|---:|---:|---:|---:|---:|---:|
| unguided | 0.00 | 100.00 | 0.9272 | 0.01455 | 0.03423 | 2.32 |
| overwrite | 100.00 | 100.00 | 0.8016 | 0.01455 | 0.61799 | 2.32 |
| clamp | 100.00 | 100.00 | 0.8018 | 0.01659 | 0.61822 | 2.30 |
| independent_independent | 10.90 | 100.00 | 0.9249 | 0.01526 | 0.04800 | 2.32 |
| independent_joint | 11.17 | 100.00 | 0.9249 | 0.01523 | 0.04751 | 2.31 |
| independent_common | 11.36 | 100.00 | 0.9259 | 0.01553 | 0.04742 | 2.45 |
| shared_independent | 7.32 | 100.00 | 0.9268 | 0.01628 | 0.04424 | 2.31 |
| shared_joint | 7.23 | 100.00 | 0.9273 | 0.01622 | 0.04247 | 2.33 |
| shared_common | 10.68 | 100.00 | 0.9261 | 0.01525 | 0.04656 | 2.46 |
| stratified_independent | 11.07 | 100.00 | 0.9259 | 0.01617 | 0.05080 | 2.35 |
| stratified_joint | 10.84 | 100.00 | 0.9260 | 0.01616 | 0.04915 | 2.35 |
| stratified_common | 10.81 | 100.00 | 0.9252 | 0.01524 | 0.04621 | 2.49 |
| joint_constant_const_0.00 | 10.42 | 100.00 | 0.9260 | 0.01635 | 0.04675 | 2.37 |
| joint_hand_written_hw_ramp_down | 8.82 | 100.00 | 0.9267 | 0.01609 | 0.04577 | 2.34 |
| joint_searched_search_5 | 10.06 | 100.00 | 0.9261 | 0.01626 | 0.04758 | 2.38 |
| common_constant_const_0.00 | 11.39 | 100.00 | 0.9251 | 0.01528 | 0.04911 | 2.50 |
| common_hand_written_hw_ramp_up | 9.86 | 100.00 | 0.9261 | 0.01525 | 0.04685 | 2.52 |
| common_searched_search_5 | 10.38 | 100.00 | 0.9255 | 0.01529 | 0.04752 | 2.56 |

