# Changelog of substantive corrections

Recorded so the manuscript can stay short; each entry names the issue or pull
request that diagnosed and fixed it.

| Date | Change | Where |
| --- | --- | --- |
| 2026-06 | Net VAT liability was set to value added rather than the standard rate on value added, inflating per-firm liabilities about fivefold and producing a spurious £85k excess mass (E ≈ 8,712). Corrected to `v = 0.20 (y − x)`. | #15, #21 |
| 2026-07 | The below-threshold HMRC liability total (voluntary registrants) was calibrated against the whole below-threshold population, draining weights near the threshold and, on one build, producing a large specification-robust artifact at the £90k band edge. Now an informational diagnostic. | #23, #26 |
| 2026-07 | Near-threshold £1k-band shape targets from OBR Chart C added for 2023-24, applied side-consistently as shape (not level) targets. | #23 |
| 2026-07 | Calibration dropout was not inverse-scaled, biasing every total upward by ~5%; best-loss iterate now restored. | #32, #33 |
| 2026-07 | The average-rate taper over £85k–£105k created a smoothly dominated interval; replaced by a monotone marginal-rate taper with band top T/(1−2τ). | #32, #33 |
| 2026-07 | The behavioural solver's damped fixed-point iteration had no fixed point for abilities straddling a notch; replaced by the closed-form region-confined solve. | #34 |
| 2026-09 | The 2023-24 ONS employment table was local units (Table 18), not enterprises (Table 3); population and employment targets were on incompatible universes. Two-universe calibration (ONS frame + HMRC registered subset via registration propensity); ONS tables rebuilt by an executable ETL. | #37, #46 |
| 2026-09 | Static model: one ageing convention, deregistration-threshold gap, explicit registration rule; anchor release decomposed by data-year status. | #39, #46 |
| 2026-09 | Bunching estimator reports gross and net excess and flags a censored y_R; open ONS 5000+ band drawn log-uniform; constant-50% marginal taper added. | #38, #40 |
| 2026-11 | Correctness review of the manuscript against its artifacts and sources: three mis-rounded sweep firm counts, the 117,800 released-firm count, a stale appendix calibration cell and a stale README calibration table; the official costing is no longer described as embedding a phased registration response; the counterfactual threshold path is labelled a reconstruction of HMRC's Annex A rule; citation wording for Liu et al. (2021) and Kleven–Waseem (2013) corrected; the receipts convention behind the £21,250 dominated width is stated (statutory fixed-price width £17,000) and the double-counted "vanishes above one half" input-VAT variant removed; data vintages and provenance labelled. The claims check now compares values as delimited tokens, renders signs from values and no longer rewrites `claims.json` (its dominated-band claim had been checking the string "0"). | #61, #63 |
| 2026-11 | Bunching estimator: threshold-aligned bins (the £85k bin previously straddled the threshold), full end bins over (£20k, £140k], closing-bin interpolation from the bin's lower edge and y_R = T* when there is no excess, and b_LLAT redefined to Liu et al. (2021) eq. 20 (signed, below-threshold numerator; it previously summed positive gaps on both sides). Headline 2023-24 E 5,496 → 9,652, net excess −5,553 → +3,431, b_LLAT 5.350 → 0.363; 2024-25 E 10,269 → 13,802, b_LLAT 4.978 → 1.636; recovery 0/28/45% → 34/68/81%; seed half-range on E ±165 → ±401. Seed sensitivity no longer reuses an unvalidated cached build; the behavioural model's baseline notch now honours the threshold argument (no result change). | #61 §4, #64 |
| 2026-12 | The notch model now uses the statutory base: a registered firm owes 1/6 of customer receipts, not 20% (VATA 1994 s.19(2)). Dominated width £21,250 → £17,000; taper band top £141,667 → £127,500; linear taper −£1,406m → −£1,106m; constant 50% taper −£968m → −£784m. The count of 142,800 firms "in the dominated band" is withdrawn, because the band is in receipts and the data hold VAT-exclusive turnover. Relief bands are defined as relief on net VAT. Threshold cuts and the April 2024 comparison are reported at both ends of the assumption about unregistered firms. Registration uses "exceeds" (`>`), as in the statute. | #60, #61 |
| 2026-12 | HMRC tables come from a scripted extract. Four suppressed 2024-25 sector cells, which had carried 2023-24 values, are now missing; the revised 2023-24 series, Table 5a2, Table 7 and Table 9 are added. Calibration fit is reported before and after the weights are optimised. Placebo A is smooth over the whole estimation range. Pound signs in math mode print as £ in the PDF. | #61 |
| 2026-12 | The static accounting is checked against policyengine-uk's firm VAT rules (draft PR, pinned commit). One difference in law: whether firms that were free to leave VAT in one year are on the register in the next. The model takes each year on its own and has them back; the Act does not require that (Schedule 1, paras 1, 4 and 13(1)). The April 2024 comparison now leads with the range over conventions (2025-26: −£38m to −£382m) and shows both cases (−£234m and −£371m). The Ledger comparison skips cells HMRC suppressed and counts them, and the descriptive figures follow the source switch. | #61 |
| 2026-12 | Both populations are rebuilt on newer sources: HMRC's December 2025 release for 2023-24 (the figures used before were provisional) and the ONS 2026 edition for 2024-25 (before: 2025 edition, whose turnover was a year older than the HMRC tables). The code is the same. The table below gives the main figures on both sets of sources. ONS changed its industry coding tool in late 2025, so sector counts are not fully comparable across editions. Seed sensitivity and placebo B are rerun. b_LLAT for 2023-24 is 0.42, 0.21 and 0.10 for seeds 42, 7 and 99. Dropping the OBR rows leaves b_LLAT at 0.675; smoothing HMRC's band step as well takes it to −0.182. The text now says that the excess comes at least largely from the calibration targets. The frame counts and densities quoted in the data section are written to `results/frame_profile.txt` and checked like the other claims. | #61 |

## Old and new sources, same code (December 2026)

£m unless stated. "Old" is the statutory-base correction on the earlier sources.

| 2023-24 population | Old sources | New sources |
| --- | ---: | ---: |
| VAT base above £85,000 | £175.1bn | £173.2bn |
| Threshold of £100,000 | −742.3 | −746.3 |
| Linear taper to £127,500 | −1,106.4 | −1,110.5 |
| Constant 50% taper | −783.6 | −786.8 |
| 10% / 15% relief band | −446.2 / −223.1 | −448.2 / −224.1 |
| April 2024 increase, 2025-26, across conventions | −38 to −382 | −41 to −383 |
| Firms within one dominated width above £85,000 | 125,852 | 126,008 |
| Bunching: E / net E / b_LLAT | 9,652 / 3,431 / 0.363 | 9,827 / 4,008 / 0.425 |
| Fit: sector counts / liability by band | 93.3% / 96.9% | 93.5% / 97.5% |

| 2024-25 population | Old sources | New sources |
| --- | ---: | ---: |
| Threshold of £70,000, 2025-26, upper figure | +186.8 | +170.6 |
| Threshold of £80,000, upper figure | +97.7 | +91.5 |
| Threshold of £100,000, 2025-26 | −445.1 | −430.8 |
| Threshold of £120,000, 2025-26 | −1,190.1 | −1,175.4 |
| Registered traders just below £90,000, against HMRC (two bands) | +59% | +57% |
| Bunching: E / b_LLAT | 13,802 / 1.636 | 11,843 / 1.405 |
| Fit: sector counts / liability by band | 92.5% / 98.1% | 92.3% / 97.8% |
