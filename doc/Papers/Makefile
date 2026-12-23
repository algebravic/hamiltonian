# Build the papers and talks in this directory (doc/Papers).
#
#   make                 every paper, talk and speaker-notes PDF
#   make papers          the papers only
#   make talks           the talks' slides only
#   make notes           speaker-notes PDFs (beamer \note pages) where a talk has them
#   make NAME.pdf        one document;  make NAME_notes.pdf  a talk's notes
#   make tempclean       remove LaTeX intermediate files, keep the PDFs
#   make clean           tempclean, and remove the built PDFs as well
#
# Papers: pdflatex, bibtex (square_sum.bib), pdflatex twice.  Talks: pdflatex
# twice (beamer needs the second pass).  On an error the end of the log is
# shown and make stops.  Figures live in figs/; the *_notes.md files are
# Markdown summaries and are not built.  The long version of the bounds paper
# needs algorithm.sty, and hampath_paper_full needs the CJK package (for
# Chinese names in the bibliography).

PAPERS := hampath_paper_full pathwidth_linear square_sum_bounds square_sum_bounds_long
TALKS  := counting_hamiltonian engineering_hamiltonian square_sum_talk pointed_set_talk stanford_talk
NOTED  := counting_hamiltonian engineering_hamiltonian pointed_set_talk stanford_talk

LATEX      ?= pdflatex
BIBTEX     ?= bibtex
LATEXFLAGS := -interaction=nonstopmode -halt-on-error -file-line-error

PAPERS_PDF := $(addsuffix .pdf,$(PAPERS))
TALKS_PDF  := $(addsuffix .pdf,$(TALKS))
NOTES_PDF  := $(addsuffix _notes.pdf,$(NOTED))
FIGS       := $(wildcard figs/*)
BIB        := square_sum.bib

.PHONY: all papers talks notes tempclean clean

all: papers talks notes
papers: $(PAPERS_PDF)
talks: $(TALKS_PDF)
notes: $(NOTES_PDF)

# Files \input by the bounds papers.
square_sum_bounds.pdf: sec_deterministic.tex app_limits.tex app_expansion.tex
square_sum_bounds_long.pdf: sec_deterministic.tex app_limits_long.tex app_expansion.tex \
                            app_algorithms.tex app_data.tex

RUN = $(LATEX) $(LATEXFLAGS)
FAIL = { tail -n 25 $(1).log; exit 1; }

$(PAPERS_PDF): %.pdf: %.tex $(BIB) $(FIGS)
	@echo "pdflatex + bibtex $<"
	@$(RUN) $< > /dev/null || $(call FAIL,$*)
	@$(BIBTEX) $* > /dev/null; s=$$?; [ $$s -le 1 ] || { cat $*.blg; exit 1; }   # 1 = warnings only
	@$(RUN) $< > /dev/null || $(call FAIL,$*)
	@$(RUN) $< > /dev/null || $(call FAIL,$*)

$(TALKS_PDF): %.pdf: %.tex $(FIGS)
	@echo "pdflatex $<"
	@$(RUN) $< > /dev/null || $(call FAIL,$*)
	@$(RUN) $< > /dev/null || $(call FAIL,$*)

$(NOTES_PDF): %_notes.pdf: %.tex $(FIGS)
	@echo "pdflatex $< (speaker notes)"
	@$(RUN) -jobname $*_notes '\def\talknotes{}\input{$*}' > /dev/null || $(call FAIL,$*_notes)
	@$(RUN) -jobname $*_notes '\def\talknotes{}\input{$*}' > /dev/null || $(call FAIL,$*_notes)

TEMP_EXT := aux log nav out snm toc vrb bbl blg fls fdb_latexmk synctex.gz

tempclean:
	rm -f $(foreach e,$(TEMP_EXT),*.$(e))

clean: tempclean
	rm -f $(PAPERS_PDF) $(TALKS_PDF) $(NOTES_PDF)
