# Additional public filing checks

Four SEC exhibits published after the CUAD release were scored with the frozen model. The review used extracted filing text including attachments, with blank lines between nonempty lines, whitespace collapsed and table separators replaced by spaces. Text extraction can change clause boundaries. The model was not tuned on these examples.

| Filing | Chunks | Flagged chunks | Governing-law language flagged in chunk |
|---|---:|---:|---:|
| [Gartner employment amendment](https://www.sec.gov/Archives/edgar/data/749251/000074925124000029/secondamendmenttoemploymen.htm) | 11 | 2 | 7 |
| [Cibus Global employment agreement](https://www.sec.gov/Archives/edgar/data/1705843/000119312525213340/d30632dex101.htm) | 76 | 9 | 52 |
| [Volato invention assignment and restrictive covenants](https://www.sec.gov/Archives/edgar/data/1853070/000114036124002350/ny20018249x2_ex10-1.htm) | 64 | 17 | 57 |
| [4D Molecular Therapeutics consulting agreement](https://www.sec.gov/Archives/edgar/data/1650648/000119312525273343/fdmt-ex10_2.htm) | 69 | 18 | 55 |
| Total | 220 | 46 | |

### Spot checks

- All four governing-law clauses were flagged. The filings were found with a governing-law search, so this is a targeted check.
- Cibus section 4.8 was split across chunks. The model flagged the change-in-control definition in chunk 28 but missed related termination language in chunks 26 and 27.
- 4D section 10.1 received an Auto-Renewal flag in chunk 42 even though extension requires mutual written agreement.

Browser and Python inference agreed on the text and category decisions for all 220 chunks. Maximum absolute margin difference was below 3e-15. These examples have no complete independent label set, so flag counts do not measure accuracy or F1. Full-text extracts and personal information are excluded from the repo.
