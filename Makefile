# Compilers and flags
CXX = g++
CXXFLAGS = -std=c++17 -O2
NVCC = nvcc
NVCCFLAGS = -std=c++17 -O2

.PHONY: all clean

# Default target compiles d-cvrp.cu
all: d-cvrp.out sen.out d-cvrp-profiling.out

d-cvrp.out: d-cvrp.cu
	$(NVCC) $(NVCCFLAGS) d-cvrp.cu -o d-cvrp.out

sen.out: sen.cu
	$(NVCC) $(NVCCFLAGS) sen.cu -o sen.out

d-cvrp-profiling.out: d-cvrp-profiling.cu
	$(NVCC) $(NVCCFLAGS) d-cvrp-profiling.cu -o d-cvrp-profiling.out

clean:
	rm -f *.out
