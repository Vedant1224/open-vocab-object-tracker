# CIS 5810 final report

- `CIS_5810_Final_Report.pdf` is the three-page report to submit.
- `final_report.tex` is the editable source. Build from the repository root:

  ```bash
  mkdir -p /tmp/cis5810_report_build
  pdflatex -interaction=nonstopmode -halt-on-error -output-directory /tmp/cis5810_report_build report/final_report.tex
  pdflatex -interaction=nonstopmode -halt-on-error -output-directory /tmp/cis5810_report_build report/final_report.tex
  cp /tmp/cis5810_report_build/final_report.pdf report/CIS_5810_Final_Report.pdf
  ```

- `evaluation/settings_comparison.csv` contains the seven December settings
  runs used by Tables 2--4. See `evaluation/README.md` for the input clip hash,
  exact commands, environment, and interpretation limits.

The source worksite video, model weights, and demo recording are not stored in
the public repository. Submit the clip and demo video to Gradescope separately,
or include working shareable links in the submission README as the assignment
allows. The report's AI-use and individual-contribution statements should be
reviewed by both group members before submission.
