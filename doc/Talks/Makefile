# Build the talks in this directory.
#
#   make                 slides and speaker-notes PDFs for every talk
#   make slides          slides only
#   make notes           speaker-notes PDFs (beamer \note pages) where a talk has them
#   make NAME.pdf        one talk;  make NAME_notes.pdf  its notes
#   make tempclean       remove LaTeX intermediate files, keep the PDFs
#   make clean           tempclean, and remove the PDFs as well
#
# Each talk is run through pdflatex twice (beamer needs the second pass for
# navigation and page references).  On an error the last lines of the log
# are shown and make stops.  The *_notes.md files are plain Markdown
# summaries; they are not built.

TALKS  := counting_hamiltonian engineering_hamiltonian square_sum_talk
NOTED  := counting_hamiltonian engineering_hamiltonian

LATEX      ?= pdflatex
LATEXFLAGS := -interaction=nonstopmode -halt-on-error -file-line-error

SLIDES_PDF := $(addsuffix .pdf,$(TALKS))
NOTES_PDF  := $(addsuffix _notes.pdf,$(NOTED))
FIGS       := $(wildcard figs/*)

.PHONY: all slides notes tempclean clean

all: slides notes
slides: $(SLIDES_PDF)
notes: $(NOTES_PDF)

%.pdf: %.tex $(FIGS)
	@echo "pdflatex $<"
	@$(LATEX) $(LATEXFLAGS) $< > /dev/null || { tail -n 25 $*.log; exit 1; }
	@$(LATEX) $(LATEXFLAGS) $< > /dev/null || { tail -n 25 $*.log; exit 1; }

%_notes.pdf: %.tex $(FIGS)
	@echo "pdflatex $< (speaker notes)"
	@$(LATEX) $(LATEXFLAGS) -jobname $*_notes '\def\talknotes{}\input{$*}' > /dev/null || { tail -n 25 $*_notes.log; exit 1; }
	@$(LATEX) $(LATEXFLAGS) -jobname $*_notes '\def\talknotes{}\input{$*}' > /dev/null || { tail -n 25 $*_notes.log; exit 1; }

TEMP_EXT := aux log nav out snm toc vrb bbl blg fls fdb_latexmk synctex.gz

tempclean:
	rm -f $(foreach e,$(TEMP_EXT),*.$(e))

clean: tempclean
	rm -f $(SLIDES_PDF) $(NOTES_PDF)
