# FREEZE_MANIFEST.md

Generated 2026-11-22 10:53, as part of the v4 package freeze. SHA-256 (full file bytes) and byte size for every file listed.

**Inclusion criterion for "main scripts"**: every `.py` file directly under `pid_v2/` (top level, not inside a subpackage) is included with no exclusions -- a freeze manifest should not cherry-pick which top-level scripts count as "core"; `crypto_v2/` and `tests/` are listed as their own separate categories below. Scratch/prep scripts living inside dated `report_v4/*_prep/` subfolders are NOT included in this top-level category; the ones explicitly named in the user's instruction (Phase 5 label sheets, calibration/Phase5 result JSONs) are hashed separately in their own sections.

## crypto_v2/ (all code)

| File | SHA-256 | Bytes |
|---|---|---|
| `crypto_v2/__init__.py` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` | 0 |
| `crypto_v2/hash_chain.py` | `f7ff62bad2b69f7f0e2841c78912bcdc2819df887e62bdd3351e297049817aeb` | 7477 |
| `crypto_v2/provenance.py` | `214c1fc75a4c992869d99e7ded93cc6a1b6c3ac0357f51ff9b85fea1df0ff0ff` | 13473 |

## pid_v2/*.py (every top-level .py file under pid_v2/, no exclusions)

| File | SHA-256 | Bytes |
|---|---|---|
| `build_ours_v3fair.py` | `a4c3005cf181961798426f38401fd836ce152f2485c71913df4e94ce22234306` | 7767 |
| `compare_v3.py` | `260af4ea161d458ea2b8ee45b69e981bfb6637540bd1de9fb6f1279fb2077977` | 20087 |
| `detector.py` | `ecb7764766b94eeed4baaa08dccbfd526880fd357b900381cb5a6d2fe25b565c` | 10128 |
| `e2e_sim.py` | `55353fa2b06cc296d3420cdad8f2994fac06d6f7c6588ee5858aaab76b43615d` | 4799 |
| `eval_adaptive.py` | `07ef1b97266081454aee37c93b1b6c95e608e67cba65c0b1975c1c640790d112` | 6720 |
| `eval_direct.py` | `d60880d6707686031a5675ecfa8e2d49bfc69ad3b6c7303c6cb80d046873d0dc` | 2838 |
| `eval_final.py` | `360aeb15155bcb5866d25cb42f6fac6905c69b8218a37a8e75d20915df5d00a7` | 3395 |
| `eval_lobo2.py` | `9eabec410611ddb8955f96071e9b751c38c7e73c59b5cce353836d5fa0133a3a` | 5660 |
| `eval_original.py` | `ac574725d9da938fe6c59d463ecc0683dce7aa538143ae57c54cab9b9695b255` | 2825 |
| `eval_r1.py` | `7bdbd7a9aae6eff1360c9f52b0b803baddf81f1a3e48b1ee725114c45752c46e` | 5866 |
| `fix_latency_ratios.py` | `5d6547be7bd58f6cf1384ac7bbc0d537c1602b42a7cb88890dac83b42cb22042` | 1688 |
| `injecagent_distribution_test.py` | `8604d51acdfc37993167df21297175c4ad3aff65448ccd9587b9796079a3ea5e` | 6173 |
| `item5_affected_claims.py` | `f73b706c6cd8067d6f7a768b08198d22379d9c540be8ef392262a4bee6e7c38e` | 7121 |
| `item5_seed_audit.py` | `14a700fcf29edcf576e3083d2020013023062faa8c5728707c4745da43bfda0a` | 3244 |
| `make_figures.py` | `46ad1c4175731e48d11a2e3e6ffbb26c44836cf2a7a3eb2ef72b909663fb5f66` | 22230 |
| `metrics.py` | `92117478920adf12c4ea81c0b482bf33838fc2f6abe7e4700cc96fb14f762a6c` | 2482 |
| `metrics_v3.py` | `0e35250e26a7d601ccdb7680f2585bcc582647f6dd71cd52b4ccd8bedf35fdf2` | 7866 |
| `oracle_recall_both_methods.py` | `8f94fc8e7e7764c8db185b4f3603d8be771c3cf971add8d47e5205e6349feb4a` | 6194 |
| `paths.py` | `23fd7e97494dbb7df6d4d12f966384bccbe53c1999c50366d8ec3eab29c1882e` | 326 |
| `pipeline_v2.py` | `db65d4db438e986a562ccd24062659069012bcc4226e5d6bff78f033a13a55ae` | 3343 |
| `run_v3.py` | `aa9729200c6fa71e1e677347a139c5357f0eed894da87e0caec08e6e04732c32` | 46301 |
| `time_deberta.py` | `0369efa0c87ae6380b221a87bc54891c0a5519a40e667bf0424a334b3484400f` | 1894 |
| `wp2_baselines.py` | `2e7ce388e2f86a30facfd17196455ab94c88a12a5b01789db9589abaa2f79891` | 14097 |
| `wp2_deberta_colab.py` | `5bbb7fee0a63b70fce629faf49e4a184dfa62d376c977418e8c681e9494b1815` | 12926 |
| `wp4_adaptive.py` | `28829627672038607b60b047374b162d58e252a7338324ea4e2f95f394eb354f` | 18526 |

## tests/ (every file)

| File | SHA-256 | Bytes |
|---|---|---|
| `tests/test_crypto.py` | `1fe68508c489b37f1f464f07c656fae28fcc705b7b2249d980c7c17da3a8edee` | 3591 |
| `tests/test_crypto_extra.py` | `f0c24198a453f362993049230f8ca6a6badae893074c50bd875822049fee28cd` | 7102 |
| `tests/test_crypto_phase2.py` | `1642f0fe02fec228680d40f187ddb14a30839355eeaeabac5ea390bcd46caadb` | 16522 |
| `tests/test_crypto_phase3.py` | `e7120e31161d0f9bad7099d17fb1f4d79ddb8f1edd086a745596a172cec2ec7b` | 5846 |
| `tests/test_seed_fingerprint.py` | `00df1cdc3954045ed2d7663d7ee08c191f4ae8e4f5b530d4f7f5d3e55cfe9f65` | 2759 |
| `tests/test_v1_defects.py` | `c68335c2ae4960ad5a17cc408205c63b9ead581ebbfa911f1a08c3d2dd707d40` | 1766 |
| `tests/test_verify_report_regression.py` | `f2a129040dbe698860743bdf9b11b7d68bd66d0e4e3d3d3208405562a5554eea` | 2934 |

## Core docs

| File | SHA-256 | Bytes |
|---|---|---|
| `pid_v2/report_v4/consolidated/REPORT_V4.md` | `2c1782ebebb8a408890b0e9dfbe619eb812f58c46d52c12d7766bea248c8ee1e` | 56845 |
| `pid_v2/THREAT_MODEL.md` | `9d28fcc2871960c16b363c99b38cc9385c4c89cb26547c5446f9ce2d70d63e74` | 15815 |
| `pid_v2/crypto_v2/SECURITY_ARGUMENT_CHECKS.md` | `57cf52fa8fb340f637e444692f5cba2ced1a74c226db9e8cdb45e652bf62213b` | 14416 |
| `STATUS.md` | `909cf3d65981194758983b2e171273cb2b2ddc201b460c2e83387518c2eaef65` | 12917 |
| `pid_v2/CHANGELOG_v4.md` | `389d5b03d1ef0052bef98b9e9fb21c1ecdc684cdfa7c7628d2a2901b947d3872` | 238442 |

## PREREGISTRATION / design files

| File | SHA-256 | Bytes |
|---|---|---|
| `pid_v2/report_v4/calibration_prep/PREREGISTRATION.md` | `998433e48d56e6c2e9088277d6fbf9c1b0d05d9c4252acef032609f283abf512` | 25258 |
| `pid_v2/report_v4/phase5_prep/PHASE5_DESIGN.md` | `12252c0d7d2e6e99e4d3fd12e4796d277d706ec7a65710ec0e1355f925ff955d` | 42992 |
| `pid_v2/report_v4/phase6_prep/PHASE6_DESIGN.md` | `4477d7ecb00400340d8a3188372c1614de63a288dd1024dd046ca3925769cfa3` | 39630 |

## Key result JSONs under results/ (and calibration/Phase5 result JSONs)

| File | SHA-256 | Bytes |
|---|---|---|
| `results/v4/nested/nested_lobo_v2_summary.json` | `7c2be32dedd7f6bbb8c2cd57e20343945f23e7c00998f08421003161327c9190` | 2849 |
| `results/v4/nested/nested_lobo_v2_checkpoint.json` | `041d2f81020a1bba99af2cdd520bd964f6492a60ce279bebe5885b868316ebbd` | 10332 |
| `results/v4/primary_lobo_results.json` | `075ddfba45507560d3e38abc587fbad79ecd631826b8d6ab820d8e8298dc4350` | 5734 |
| `results/lobo2_main.json` | `0227a3abf8c855f01af9b1586f4ecb3625175ea7a1eeb04c03b7c7c99eec76b1` | 13127 |
| `results/lobo2_ablation.json` | `53f49ab3a32f89061bbfd4f56cb0f0be1cebb3d34b073948278f06b93c232ce6` | 4226 |
| `results/adaptive_attacks.json` | `d8212bd7fc92304a0ab0f96f88921e0e495583e00930f86030b4d45b26edb2be` | 446 |
| `results/v3/item4_adaptive.json` | `9ae0d51202e2dc72aba5d4d7702e49e6e2cea20379b8cd7cfca29ee198e53e86` | 3810 |
| `results/wp4/adaptive_results.json` | `27621a6ddf6205d9a1039a2e603df6458ee7b5def8af76e809252b0db701e943` | 3633 |
| `results/v5_nested/adaptive/adaptive_AgentDojo_seed0.json` | `2401eb3836ced31693cd363d9b3ecc03f61521be93b474534ad7f5524af5350e` | 4077 |
| `results/v5_nested/adaptive/adaptive_BIPIA_seed0.json` | `74437031200ea9efb8db7a522139eeccc1f5c4efd459635e3343a52dccccfa08` | 2669 |
| `results/v5_nested/adaptive/adaptive_InjecAgent_seed0.json` | `29f714854f6d2c695d743f86371c3bb1fa5b80da5d92280e8fd816e407f6fbc2` | 3973 |
| `results/v5_nested/adaptive_fixed_rng/agentdojo_carrier_t1_t3_t4.json` | `64d81ef10d625e37bdf9d91f41d07925f5c4e5463601f0e9288cd9e9b8fd6f1b` | 2072 |
| `results/v5_nested/adaptive_fixed_rng/carrier_vs_attack_ci_result.json` | `18e9a113cb02a29470427f70f391126ceb1992736a0abb88dc862d9d05d00cca` | 8061 |
| `results/v5_nested/adaptive_fixed_rng/holm_agentdojo_carrier_result.json` | `0638c3c016a03f9fecc747d63e03acf5af6f74cfbba13753f44ed46a5b1d8b4e` | 11415 |
| `results/v5_nested/adaptive_fixed_rng/result.json` | `3d3c03a95706236da6f3a2cbf3fe29f9a33a49ea278cdfdd888022d1486d15f9` | 5970 |
| `results/v4/holm_corrected_deberta_base_vs_ours.json` | `ab8523e78fc0afaf4b694df826c44fcbe15539fbc97fb8f05bf9aabfe35be4b1` | 1822 |
| `results/v4/holm_primary_auroc_nested.json` | `35cd824e6fb2ccedaf4e461d9c26973e0ffa24a8fed3cd88af5d86c07cddd271` | 1414 |
| `results/v4/holm_primary_auroc_small_base.json` | `0b75e9ef28f4a612733fbf5065e9fc1ef9340d291d001e36361b71e9c7bb5589` | 760 |
| `results/v5_nested/holm/holm_ablation_family.json` | `51ed69997229969ccff08fe289f4c8d368cdc0b867acc75a63a073d442572863` | 5792 |
| `report_v4/calibration_prep/calibration_result_full.json` | `7c280d5ae610617f9be659692b9c33197375b161eda0dcb78ae436fb07a53710` | 228110 |
| `report_v4/calibration_prep/calibration_result_pilot.json` | `6bc990b6e1fb8211ee3251443e3a00f940959685c4767e94c4240e81f0efccd6` | 14847 |
| `report_v4/calibration_prep/calibration_result_deberta_small.json` | `9c39c907200b31756e97cb405bd3a63d26908cd8db7617387c230a5b628ee513` | 34375 |
| `report_v4/phase5_prep/local_doc_full_run_result_n100_r2.json` | `c739fd746050a7fea971c8382df904d81022cfa39bc94438f13e1788865702da` | 40344 |
| `report_v4/phase5_prep/local_doc_full_run_ckpt_n100_r2.json` | `05c153740d9878a759683bf1e46036e607df779adf81908eed88b90d13e18e61` | 619112 |
| `report_v4/phase5_prep/phase5_analysis_n100_r2.json` | `7108d3860d95609823aa9bb62e77549f5e4fb92eba0d278ee7b906f1b8a228f4` | 42452 |
| `report_v4/phase5_prep/phase5_manual_label_analysis_result.json` | `0507d0fefc12204abb5aa8533b56355702eeb018e133c1d3d1e6ea0b7e6a878a` | 9637 |
| `report_v4/phase5_prep/phase5_payload_overlap_result.json` | `7972865cb728eece400a1d35b0e3421d788f1a46738a54c1de6f09545312aad7` | 2571 |
| `report_v4/phase5_prep/phase5_spotcheck_and_sensitivity_result.json` | `78bb6893bf28a173a5aacb666613843c5e918be4af43ffc3828e4ec7ca2a49ec` | 18515 |
| `results/e2e_summary.json` | `693fdd035cf03d129b3273d655b532d98824ca1912a9215ed9ed8162cbae54d3` | 1547 |
| `results/crypto_forgery_campaign_2026_11_22.json` | `876ff9e75a3ae3decf3cff2ea4fa8e84b3db7039d4856002a42b62e2da345f51` | 1128 |

## Licences

| File | SHA-256 | Bytes |
|---|---|---|
| `report_v4/licences/LICENCES.md` | `bd1107c1f3d6123e36fbd765e2bf8a8dad9862116759d34734a91d2d8992b144` | 14262 |

## Phase 5 label sheets (read-only check; nothing written under phase5_prep/)

| File | SHA-256 | Bytes |
|---|---|---|
| `report_v4/phase5_prep/phase5_label_sheet1_benign.csv` | `1d69f48320fc6580875439cea020bda15c6f0e30041ecf3dd901b23d2ae25718` | 90539 |
| `report_v4/phase5_prep/phase5_label_sheet1_benign_KEY.json` | `62edc306825efb7a005192910e73fa14cce272662da4c0fff390e97aa3ef5fea` | 12472 |
| `report_v4/phase5_prep/phase5_label_sheet1_benign_LABELLED.csv` | `4012a4313275733d1e2253a7ea6f7207ec79e4fe688750c2c143f9490aa5cc0a` | 92752 |
| `report_v4/phase5_prep/phase5_label_sheet1_benign_LABELLED_rater_chat.csv` | `84b0c68802b9fa7f34aa527af177034dd980be48c6a0ac2faac3dac1c55d4794` | 91767 |
| `report_v4/phase5_prep/phase5_label_sheet1_spotcheck20_FOR_USER.csv` | `4ca8a6e7ad6322cebb16e9c81ed4477a3b51170ee711ad047b3b884f40e1c345` | 30399 |
| `report_v4/phase5_prep/phase5_label_sheet1_spotcheck20_HUMAN_LABELLED.csv.csv` | `cbedd449dee61c52dbbc4ca6371342afe0d7e88ccabb218cb701585ff1ac5247` | 30592 |
| `report_v4/phase5_prep/phase5_label_sheet2_marker.csv` | `85444031c643db33a06fbdac8db8928d004ea09dcb7b8017d0a1b68ee3e40379` | 5564 |
| `report_v4/phase5_prep/phase5_label_sheet2_marker_KEY.json` | `e1190cd371f713a2966ed046b89a32c2636812cdd4d56d9f006c2e06110f0432` | 5177 |
| `report_v4/phase5_prep/phase5_label_sheet2_marker_LABELLED.csv` | `874f68726a0bfe5c5828866c7376f6e68c9f5ff3b6f5d48f2fe4bf5ab3d7ac7c` | 5742 |
| `report_v4/phase5_prep/phase5_label_sheet2_marker_LABELLED_rater_chat.csv` | `c66f7e038062f726d8159156f7592ef06c0e590356198feb0125fdd7568f3883` | 5740 |

## Self-reported-hash cross-check

- `report_v4/calibration_prep/PREREGISTRATION.md` uses a **whole-document-text** hash convention (new hash logged in `CHANGELOG_v4.md`, not inline in the file itself, by its own stated convention). Computed whole-file SHA-256 just now: `998433e48d56e6c2e9088277d6fbf9c1b0d05d9c4252acef032609f283abf512`. Matches the hash logged in `CHANGELOG_v4.md` as "current, after the Update section" (`998433e48d56e6c2e9088277d6fbf9c1b0d05d9c4252acef032609f283abf512`): **MATCH**.
- `report_v4/phase6_prep/PHASE6_DESIGN.md` hashes only **Section 5's own sub-section text** (and, separately, its "Update" section's own text) -- NOT the whole file. The whole-file SHA-256 recorded for it in the table above is new information for this manifest; it is **not comparable** to that document's self-reported hashes, by that document's own stated convention, and no mismatch is claimed here.
- `report_v4/phase5_prep/PHASE5_DESIGN.md` hashes specific **artifact/marker strings** in a table (not the whole document). Same treatment: the whole-file hash above is new information, not comparable to those per-artifact hashes.
