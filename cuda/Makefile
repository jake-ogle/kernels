NVCC      ?= nvcc
ARCH      ?= native
CUDAFLAGS ?= -O3 -std=c++17 -arch=$(ARCH) -Iinclude -lineinfo

SRC_DIR   := kernels
BIN_DIR   := bin

SRCS      := $(wildcard $(SRC_DIR)/*.cu)
BINS      := $(patsubst $(SRC_DIR)/%.cu,$(BIN_DIR)/%,$(SRCS))

.PHONY: all run clean list

all: $(BINS)

$(BIN_DIR)/%: $(SRC_DIR)/%.cu include/cuda_utils.cuh | $(BIN_DIR)
	$(NVCC) $(CUDAFLAGS) $< -o $@

$(BIN_DIR):
	mkdir -p $(BIN_DIR)

run: all
	@for bin in $(BINS); do \
		echo "=== Running $$bin ==="; \
		./$$bin || exit 1; \
	done

list:
	@echo "Kernels: $(BINS)"

clean:
	rm -rf $(BIN_DIR) build
