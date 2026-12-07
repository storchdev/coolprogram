CFLAGS ?= -O3 -march=native -ffast-math -fopenmp -Wall -Wextra -Wno-unused-parameter

# make      → ./coolprogram      CPU renderer (OpenMP)
# make gpu  → ./coolprogram-gpu  rays on the GPU through OpenCL (same file, built with -DGPU); g toggles CPU/GPU
coolprogram: coolprogram.c
	$(CC) $(CFLAGS) -o $@ $< -lm
coolprogram-gpu: coolprogram.c
	$(CC) $(CFLAGS) -DGPU -o $@ $< -lm -lOpenCL
gpu: coolprogram-gpu
all: coolprogram coolprogram-gpu
clean:
	rm -f coolprogram coolprogram-gpu
.PHONY: gpu all clean
