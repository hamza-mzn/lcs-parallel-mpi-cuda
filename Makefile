# Makefile — Projet LCS (séquentiel, MPI, CUDA)
# make          : compile seq + MPI (+ CUDA si nvcc est présent)
# make cuda     : compile uniquement la version CUDA
# make test     : tests de validation croisée
# make bench    : benchmark complet (voir scripts/bench.sh)
# make report   : compile le rapport LaTeX

CC      ?= gcc
MPICC   ?= mpicc
NVCC    ?= nvcc
CFLAGS  ?= -O2 -Wall -Wextra -std=c11 -D_POSIX_C_SOURCE=200809L
NVFLAGS ?= -O2
BIN     := bin

HAVE_NVCC := $(shell command -v $(NVCC) >/dev/null 2>&1 && echo yes)

TARGETS := $(BIN)/lcs_seq $(BIN)/lcs_mpi
ifeq ($(HAVE_NVCC),yes)
TARGETS += $(BIN)/lcs_cuda
endif

all: $(TARGETS)

$(BIN):
	mkdir -p $(BIN)

$(BIN)/lcs_seq: src/lcs_seq.c | $(BIN)
	$(CC) $(CFLAGS) $< -o $@

$(BIN)/lcs_mpi: src/lcs_mpi.c | $(BIN)
	$(MPICC) $(CFLAGS) $< -o $@

$(BIN)/lcs_cuda: src/lcs_cuda.cu | $(BIN)
	$(NVCC) $(NVFLAGS) $< -o $@

cuda: $(BIN)/lcs_cuda

test: all
	bash tests/check_correctness.sh

bench: all
	bash scripts/bench.sh

report:
	cd report && latexmk -pdf -interaction=nonstopmode -halt-on-error report.tex

clean:
	rm -rf $(BIN) results/raw.csv
	cd report && latexmk -C >/dev/null 2>&1 || true

.PHONY: all cuda test bench report clean
