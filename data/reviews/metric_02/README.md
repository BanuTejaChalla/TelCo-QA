# M02 reviewed pairs

On 2026-12-12 the local file `outputs/metric_02/transliteration_candidates_reviewed.csv` was copied byte for byte to this directory. Its original reviewer identity and decision dates are unknown. The preservation date is not a review date.

- Review SHA-256 `685bc4b2d8fbecb7bd45f2559d009fee16b2b79a32e7227188383a4efeed0e59`. The local Git attribute disables newline conversion for this snapshot.
- Reference workbook `data/raw/TelCo-QA-Dataset.xlsx`, SHA-256 `648793e885a3fa858274cde76c07343779e57e259b81224783dcb2e527903316`. Association verified by candidate replay, without an original generation manifest.
- Hybrid implementation introduced at `7c40028`, default Config, wordfreq 3.1.1 and optional FastText off. All 546 unordered pairs are distinct. Decisions comprise 51 yes, 494 no and 1 unsure. Preserve every row, including negative and uncertain decisions.
- The preservation check reviewed the vocabulary and schema, validated field shapes and evidence names, and found both canonical_form and review_notes blank throughout. No apparent personal contact information, raw sentences, credentials or reviewer identifiers were found.

Treat the CSV as a frozen input. Copy it under its existing filename into a new output directory before calling the hybrid scorer. Never use this directory as an output directory. Preserve future revisions separately with provenance. See [validation](../../../docs/BASELINE_VALIDATION.md).
