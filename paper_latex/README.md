# ICME 2027 paper

Run these commands inside paper_latex with TeX Live 2026.

    latexmk -pdf main.tex
    latexmk -pdf supp.tex
    latexmk -pdf roman.tex

main.tex uses the IEEE SPS conference class v1.1 in double-anonymous mode. The class is the existing local ICME project copy from the [public mirror](https://github.com/ptrnghieu/research-ideas/blob/dec345c514e73e2afe618bcfc9e1b011edaa665c/papers/d2-icme2027/ieeeconf.cls). The project patches the anonymous placeholder to match the [ICME 2027 instructions](https://2027.ieeeicme.org/authors/initial-author-instructions). roman.tex builds the same text with IEEEtran conference numbering for editorial review.

The main and supplementary papers use the frozen PDF files in the adjacent figures and paper_assets directories. Keep those paths when copying the project. The supplementary submission ZIP should contain supp.pdf only. Do not submit the source archive.

The experimental record is commit d0442b005f4afc378b5518b315d1f2d894427bf7. The figures are from eda3a9424b9ead9d888eacdb1cb4d265c12a50ec. No model or data is required to compile the papers.
