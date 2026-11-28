# Local 2015 liquidity recovery audit — 2026-11-28

**Verdict: 44 provisional liquidity candidates, not yet approved return histories.**
All 45 audited archive series have complete 252-session 2015 OHLCV and pass the
mechanical checks. DISCK is excluded under the existing one-share-class rule in
favour of DISCA. No candidate has a matching cached Yahoo daily reference, so the
audit does not independently validate their dollar-volume levels or investment
return chains. The frozen universe and model results are unchanged.

## Coverage and numerical checks

The input group is the 111 names labelled `no_history` by the original Yahoo
selection run. That label means missing or insufficient history in that run;
it does not establish that no historical data exists elsewhere.

| Result | Count |
|---|---:|
| Group to investigate | 111 |
| Local FNSPID archive file present | 53 |
| At least 200 positive 2015 close/volume observations | 45 |
| Complete 252-session coverage and all mechanical checks passed | 45 |
| Provisional liquidity candidates after share-class rule | 44 |
| Duplicate issuer share class excluded | 1 (DISCK) |
| Matching cached daily reference for an audited candidate | 0 |
| Approved complete investment return histories | 0 |
| Present but insufficient 2015 coverage | 8 |
| Absent from the local archive | 58 |

The eight present but insufficient files are ADT, DOW, FOX, FOXA and SE (zero
2015 rows), HPE (52), KHC (126) and PYPL (126). Together with the 58 absent
files, these leave **66 names unrecovered by this coverage screen**. A short
listing history is a separate problem from missing vendor data; do not fabricate
a full-year volume history by extrapolating partial listings.

For each of the 45 complete series the script checks finite positive OHLCV,
OHLC ordering, duplicate/invalid dates, missing/unexpected sessions and fractional
volume. There are no failures. There are also no daily close moves exceeding
25%; that diagnostic alone cannot prove correct adjustments or identity.
The calendar is the frozen SPY 2015 session calendar.

Liquidity is the arithmetic mean of daily `close × volume`, expressed in USD
millions per session. The audit does **not** multiply dividend-adjusted close
by the archive volume. Reciprocal split changes to price and share units leave
this product invariant, but the units must be checked for the actual security.

## Adjustment controls and limits

Forty-nine other archive names have 252 overlapping 2015 sessions in the project's
frozen Yahoo snapshots. All 49 pass the dollar-volume comparison: the largest
per-security 99th-percentile absolute error is **0.003422%**, well below the 1%
diagnostic threshold. For example, AAPL has archive/reference close ratio 4 and
volume ratio 0.25; AMZN has 20 and 0.05. Their products agree.

This is corroboration across frozen vintages of the same upstream vendor,
**not an independent exchange or vendor validation**. It supports the archive's
2015 price/volume convention on the control sample. It does not establish the
same convention for every unreferenced candidate, justify applying a global
rescaling factor, or repair the known later archive stitch. A different vendor's
2015 daily close and volume for these 45 securities is still needed before
promoting the provisional liquidity figures.

## Security identities and corporate actions

All 45 have an inventory row, a legacy constituent label and an explicit recovery
decision in [candidates.csv](local_liquidity/candidates.csv). Fourteen have linked
primary-source identity/lifecycle annotations in
[the audit configuration](../configs/local_liquidity_identity.yaml). The other
31 retain an explicit unverified identity/terminal-history status. These
annotations are not permanent-security-ID validation or a complete corporate
action ledger, even for the fourteen documented cases.

The cases that directly affect interpretation include:

- **CTRA:** the archive's 2015 CTRA observations are identical to its COG file
  for all 252 OHLCV rows. They represent Cabot's historical chain. COG is not
  separately present in the old 509-name candidate file. Cimarex (XEC) was a
  separate 2015 issuer; their later merger is no reason to combine 2015 liquidity.
- **AGN:** distinguish the Actavis successor that adopted AGN in June 2015 from
  the earlier Allergan security that also used that ticker. The source filing
  documents the rename; it does not independently authenticate every archive row.
- **TGNA/GCI:** original Gannett became TEGNA during 2015; the publishing spinoff
  separately used GCI. Concatenating those ticker files would mix securities.
- **DISCA/DISCK:** separate Series A and C securities of one issuer. DISCK's
  numerical quality passes, but the existing selection rule retains DISCA.
- **ADS and K:** subsequent renames and spinoffs need explicit identity and
  distribution accounting when reconstructing returns.
- **CHK, FTR, DO, MNK, ENDP and BBBY:** later reorganisations/cancellations require
  terminal proceeds and successor securities to be handled explicitly. DO also
  had warrant entitlements; blanket zero proceeds are not a validated treatment.

Primary sources are linked per case in the configuration and CSV. Later failures
are recorded only to prevent stitching successor quotes to predecessor stock.
**They never disqualify otherwise valid 2015 liquidity:** doing so would add
survivorship bias. No post-2015 market outcomes are used in these diagnostics or
to select candidates; no model training/evaluation was run.

## Concentrated trading days

Three names have more than 5% of their annual dollar volume on one session:

| Ticker | Largest day | Share of annual dollar volume |
|---|---|---:|
| HBI | 2015-03-20 | 8.15% |
| ATVI | 2015-08-28 | 7.19% |
| QRVO | 2015-06-11 | 6.59% |

Each date coincides with an announced S&P 500 addition at that session's close:
[Hanesbrands](https://www.spice-indices.com/idpfiles/spice-assets/resources/public/documents/155157_5100celgkmiactdnrnbravpeqixslghbi.pdf),
[Activision Blizzard](https://press.spglobal.com/2015-08-27-Activision-Blizzard-United-Continental-Holdings-Set-to-Join-the-S-P-500)
and [Qorvo](https://press.spglobal.com/2015-06-09-Qorvo-Set-to-Join-the-S-P-500-WisdomTree-Investments-to-be-Added-to-the-S-P-MidCap-400).
Index-related trading is a plausible explanation, not proof that the printed
volumes are correct. Retain the observations and flag the concentration; do not
drop or winsorize them to obtain a preferred ranking.

## Largest provisional liquidity figures

These are archive-derived screening figures, not independently verified levels.
The complete descending table of all 45 is in the candidate CSV.

| Ticker | Mean daily dollar volume (USD millions) |
|---|---:|
| AGN | 970.35 |
| WBA | 384.50 |
| PXD | 311.41 |
| ALXN | 291.07 |
| CHK | 237.37 |
| ENDP | 231.55 |
| EA | 218.21 |
| ATVI | 214.71 |
| MRO | 208.99 |
| DFS | 201.75 |

These magnitudes make the missing-name problem material. Historical sectors,
dated constituent evidence and corroborated liquidity are needed before a new
universe can be ranked. The 60 additional names previously lost to the current-
sector lookup remain a separate issue. This audit does not repair the legacy
cohort or approve replacing its 25 stocks.

## Reproduction and artifacts

From the repository root, with the existing private local inputs available:

```powershell
python scripts/audit_local_liquidity.py
python -m pytest -q
```

- [Candidate diagnostics and decisions](local_liquidity/candidates.csv)
- [Coverage of the original 111 names](local_liquidity/coverage_111.csv)
- [49 snapshot control comparisons](local_liquidity/snapshot_controls.csv)
- [CTRA/COG alias check](local_liquidity/alias_checks.csv)
- [Source and code hashes](local_liquidity/manifest.json)
- [Validation record](local_liquidity/validation.json)

The script reads only 2015 rows for numerical analysis. Source file hashes cover
the complete private files for provenance. Extracted daily bars and row-level
diagnostics remain under ignored `data/interim/local_liquidity/`; only aggregate
diagnostics, annotations, code and hashes are committed. The seven new regression
checks exercise calendar gaps, invalid bars, reciprocal split units, mismatched
volume units, empty archive years, share classes and avoiding hindsight exclusions.

The next data task is to corroborate these 45 series using permanent security
identifiers and another vendor, then recover eligible missing names and dated
historical sectors. A revised cohort would require a separately documented
selection and a fresh experiment before any unbiased research claim.
