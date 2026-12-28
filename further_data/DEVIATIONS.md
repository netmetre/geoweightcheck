# Deviations from PROTOCOL.md

Before the first scores
1. The limits against entry errors and the thinning of the ocean casts were written into prepare.py right after the protocol was saved.
2. The latitude of the glaciers was signed in the first version of prepare.py, while the protocol says absolute. The run was stopped before a score of the ice data was written, and the table was rebuilt.
3. Selections in prepare.py that the protocol does not name: respiration records with quality flags Q10 to Q15 left out, annual flux limited to 0-5000 g C/m2, missing mid-year replaced by the median; ice points flagged as suspect or with zero thickness left out; soil records assigned to the state that contains the county center, or to the nearest state within 0.5 degrees; ocean values with a World Ocean Database quality flag left out; ocean records without a cruise identifier not scored by cruise.
4. The single ocean years use 5000 instead of 20 000 random assignments.

After the first scores, following an independent review of the first run
5. Ice: 735 glacier identifiers of the database included several entries for one glacier (other surveys, other sources, parts). Parts of a withheld glacier could thus be in the training data, against the protocol. Identifiers with the same name within 50 km, or with over 30% of their points within 100 m of another, (points thinned to a 50 m grid) were joined, which gives 537 glaciers or connected glacier complexes (487 with at least 10 cells). The fits were repeated.
6. Respiration: spelling variants of country names were joined (for example UK and United Kingdom), and 43 exact duplicates were removed. The fits were repeated.
7. The results of the first run are kept in results/first_run. The corrected run is the one reported.
8. followup.py was written after the main results were known. Its outcomes (combined random reference, change of the best method against random assignment, ratio against t, bands of the ratio, neighbor similarity) are post hoc.
9. The paper counts methods within 0.1% of the lowest error as tied when it says that the best method changed. The protocol has no rule for ties. This one was taken from the air quality benchmark after the results were known. It gives 3 changes in nine targets (2.9 expected) instead of 5 (3.1 expected) for MAE, and 7 with either rule for squared error (3.8 and 3.9 expected). The total over all comparisons of the paper and the same total with other regional units (reproduce/reference_range.py) are post hoc as well.

Known and left as they are: 25 joined groups contain more than one glacier name (the largest is Kongsbreen, Kronebreen and Vonbreen), about 1.2% of the points still lie within 100 m of another group, and four respiration records labeled Congo are from the Democratic Republic of Congo.

scripts/review_checks/reference_checks.py holds two post hoc checks adapted from a second independent review: random counts that are clustered in space, and random signs of the gains.

Not a registration: the protocol and its checksum were saved locally on the day of the analysis.
