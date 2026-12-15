# Third-party code

The state-continuation implementation builds on [EvSpark](https://github.com/dhnihaoya/EvSpark),
locked in `config/sources.lock.json`. Its MIT license is reproduced below.
Other upstream dependencies are downloaded separately and retain their own licenses.

MIT License

Copyright (c) 2026 EvSpark Authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

## Evo 2 model configuration

`config/evo2-7b-1m.yml` is copied unchanged from the pinned Evo 2 0.5.5 package.
Its upstream license is included in `config/evo2-LICENSE.txt`.

## evo2_flash comparison backend

The optional comparison backend uses [evo2_flash](https://github.com/evo-design/evo2_flash),
by Garyk Brixi and Yukun Alex Hao, under Apache License 2.0. The unchanged source
is pinned to `c71eb6f4bee7d45683c3a4b76a4eacf0dda0e189` in
`config/flash/source.lock.json`.
The upstream NOTICE attributes the model configuration to the Arc Institute
Evo 2 package. The separately downloaded vLLM runtime retains its own
upstream licences.

## Assay data and reference sequences

The benchmark panels use variants and functional measurements from the
following studies. The repository contains derived labels or ranks.
The original data rights and attribution remain with the respective sources.

- [BRCA1, Findlay et al. (2018)](https://doi.org/10.1038/s41586-018-0461-z)
- [BRCA2, Sahu et al. (2025)](https://doi.org/10.1038/s41586-024-08349-1)
- [VHL, Buckley et al., Nature Genetics (2024)](https://doi.org/10.1038/s41588-024-01800-z)
- [BAP1, Waters et al., Nature Genetics (2024)](https://doi.org/10.1038/s41588-024-01799-3)
- [DDX3X, Radford et al., Nature Communications (2023)](https://doi.org/10.1038/s41467-023-43041-4)
- [TP53, Funk et al., Nature Genetics (2025)](https://doi.org/10.1038/s41588-024-02039-4)
- [RAD51C, Olvera-Leon et al., Cell (2024)](https://doi.org/10.1016/j.cell.2024.08.039)
- [LDLR, Large-Scale Functional Characterization, JACC: Basic to Translational Science (2025)](https://doi.org/10.1016/j.jacbts.2024.10.006)
- [SCN5A, O'Neill et al., European Heart Journal](https://doi.org/10.1093/eurheartj/ehaf874)

BRCA1 windows use GRCh37 chromosome 17 (NC_000017.10). BRCA2 windows
use GRCh38 chromosome 13. The other fixed reference windows come from
the [UCSC Genome Browser](https://genome.ucsc.edu/) GRCh38 sequence API.
The SCN5A transcript structure comes from Ensembl (ENST00000423572.7).
