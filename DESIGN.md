# Financial editorial workspace

## Design direction

The filing is the starting point. The interface borrows the hierarchy of an annual report, with a large company name, fiscal period, a ruled statement and page references. The original blue mark anchors both themes. Curved sheets drawn in SVG echo engraved paper. Their shape is decorative and carries no financial meaning.

## Implementation plan

1. **Financial editorial** gives the filing and the research question the largest type. Use Georgia for titles and Manrope for controls. Keep the report library in a searchable popover with a visible scope summary.
2. **Financial observatory** pairs the selected financial row with a zero-based chart and its source. Use the blue accent for the latest period. Show live server activity in order and retain the audit trail.
3. **Filing studio** keeps the question beside the selected report context. Align statements with the evidence inspector, preserve page references and expose the original PDF. On smaller screens the Evidence tab gives sources the full width.
4. **Review and recovery** keep decision controls within reach, require a reason and show new stages as research resumes. Preserve questions during recoverable failures.
5. **Verification** covers empty and populated libraries, comparisons, theme changes, keyboard dismissal, narrow layouts, live agent streams and PostgreSQL-backed human review.

The overview uses reported figures. Changes and percentages belong in the research result with their calculation inputs. Missing or conflicting evidence stays visible.
