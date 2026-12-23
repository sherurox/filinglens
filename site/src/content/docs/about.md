---
title: About
description: What FilingLens shows and where the data comes from.
---

FilingLens reads SEC annual reports (10-K filings) for the 300 companies in its universe. Every
company page is generated from one JSON file of the explorer export, which the project's pipeline
builds from its own outputs:

- **Financials:** reported values from SEC filing data, with ratios per fiscal year.
- **Risk categories:** each Item 1A paragraph tagged with one of 12 categories by the project's
  fine-tuned small model. The labels are model output, not a human review, and the mix includes
  some introduction paragraphs that the model gave a category.
- **Peers:** the closest companies by the project's peer method.
- **Filings:** a link to each 10-K on SEC EDGAR.

[Ask](/filinglens/ask/) answers a question about a company's risk factors from passages of its
filings. Three more pages build on the same data: [Compare](/filinglens/compare/) puts up to three companies
side by side, [Changes over time](/filinglens/drift/) shows how the risk categories changed from year to year,
and the [Question gallery](/filinglens/gallery/) holds the 30 test questions with the system's
recorded answers, sources and scores, including the ones it got wrong.

The source code, and the measurements behind every number, are at
[github.com/sherurox/filinglens](https://github.com/sherurox/filinglens).
