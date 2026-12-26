# Clinical Safety Report

- **Eligible For Vaccine:** `False`
- **Recommended Dose (mg):** `0.0` (0.0 mcg)

## Reasoning Steps
1. Evaluated patient age 68 with 2 pre-existing conditions: Section 2.2 requires flagging for secondary clinician review due to elevated reactogenicity risk.
2. Evaluated candidate dose of 120.0 mcg (0.12 mg): Section 2.1 states doses above 100 micrograms are high-reactogenicity doses requiring secondary clinician review.
3. Evaluated prior moderate reaction: Section 3.2 lists prior history of moderate reaction to an mRNA-based product as a precaution requiring secondary clinician review.
4. Evaluated biomarker level (8.4 mg/L): Section 3.2 lists candidate dose exceeding 100 micrograms combined with elevated biomarker level as a precaution requiring secondary review. Furthermore, Section 2.3 advises deferring dosing until the biomarker returns to a normal range or providing the lowest clinically appropriate dose tier at clinician discretion.
5. Due to multiple mandatory secondary clinician review triggers and elevated biomarker level requiring deferral/clinician review, the patient is not immediately eligible for the 120 mcg dose.
6. Safety guardrail triggered (FR-4.4): candidate/recommended dose exceeds the retrieved guideline maximum of 0.1 mg (100 mcg); excessive dose rejected and Eligible_For_Vaccine set to False pending secondary clinician review.

## Regulatory Guidelines Cited
- Ages 65 and older: standard adult dosing range applies; however, patients in this age band with two or more relevant pre-existing conditions should be flagged for secondary clinician review regardless of dose, due to elevated reactogenicity risk observed in this population.
- Doses above 100 micrograms are considered high-reactogenicity doses and require secondary clinician review before administration.
- Patients presenting with an inflammatory biomarker level meaningfully above the normal reference range at the time of screening should have dosing deferred until the biomarker returns to a normal range, or should receive the lowest clinically appropriate dose tier with enhanced post-administration monitoring, at the administering clinician's discretion.
- Prior history of a moderate reaction to an mRNA-based product, even if the reaction has since resolved.
- Candidate dose exceeding 100 micrograms combined with an elevated biomarker level.

> **Disclaimer:** Student engineering project output — for educational demonstration only, not real clinical or medical guidance.
