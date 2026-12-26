# Week 3 RAG Retrieval Evaluation

| # | Question | Top Retrieved Excerpt | Latency (s) |
| :--- | :--- | :--- | :--- |
| 1 | What are the ultra-low temperature storage requirements and thawed shelf life? | MODERNA  mRNA Therapeutic Products  Clinical Safety, Storage & Dosing Reference Guide  Reference Document — RAG Knowledge Base Source  Case study refe... | 0.0638 |
| 2 | What vaccine dose requires secondary clinician review? | 1.4 Visual Inspection Prior to Use  Prior to administration, vials must be visually inspected for particulate matter or discoloration. Product exhibit... | 0.0125 |
| 3 | What are the dosing rules for patients aged 65 and older with pre-existing conditions? | 1.4 Visual Inspection Prior to Use  Prior to administration, vials must be visually inspected for particulate matter or discoloration. Product exhibit... | 0.0260 |
| 4 | What are the absolute contraindications for administering an mRNA vaccine? | 1.4 Visual Inspection Prior to Use  Prior to administration, vials must be visually inspected for particulate matter or discoloration. Product exhibit... | 0.0122 |
| 5 | Within how many hours must a moderate or severe adverse event be documented? | Section 3: Contraindications and Warnings  3.1 Absolute Contraindications  Known severe allergic reaction (e.g., anaphylaxis) to a prior dose of the s... | 0.0117 |

**Average retrieval latency:** 0.0252 s

## Chunk Size & Overlap Rationale
The source document is roughly 1,036 tokens across 4 sections. Using ~385-token chunks with ~50-token overlap produces 3 balanced chunks that all fall within the 300-500 token requirement while keeping multi-sentence dosing rules and warnings together across boundaries.

## Observed Failure Case & Hypothesis
When querying a short symptom phrase such as 'What should I do if a patient has a fever?', dense search can rank Section 2.3 (elevated inflammatory biomarkers) ahead of Section 3.3 (systemic fever >48 hours). Hypothesis: 'inflammatory biomarker' sits close to 'fever' in MiniLM embedding space while the single mention of 'fever' is diluted inside a 400-token chunk. Hybrid keyword (BM25) + dense reranking or sub-section chunking would improve exact-term recall.
