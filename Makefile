.PHONY: report

report: report.pdf

report.pdf: Makefile report.md results/tradeoffs.png results/failure_examples.png
	pandoc report.md --pdf-engine=xelatex -o "$@"
