// Ribn CUDA kernels (Stage 1: probe only).
//
// Stage 2 will port the ops.metal kernels from ribn-metal here. The cubin is
// built for sm_89 (RTX 4090 target); sm_80 is the supported floor.
//
// The single kernel below is a bring-up probe: it writes 1 to *p from the
// first thread of the first block so Stage 2 launch plumbing can be verified
// end-to-end before real ops land.

extern "C" __global__ void ribn_probe(unsigned int* p) {
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    *p = 1u;
  }
}
