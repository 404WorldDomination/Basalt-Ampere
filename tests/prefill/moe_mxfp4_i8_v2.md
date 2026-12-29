# moe_mxfp4_i8_v2 — the int8 tensor-core MXFP4 products gate

`moe_mxfp4_i8_v2.cu` drives random products through the real `Product` interface of
`src/prefill/moe_mxfp4_i8_v2.cu` and compares them value-for-value against a CPU
reference. Scales are powers of two, so the comparison is exact; the pass criterion is
a maximum relative error below `1e-6`. The `b` mode times the same products against
the production `mxfp4_run` (`src/prefill/moe_mxfp4_i8.cu`). Exit 77 (ctest skip)
without an sm_80 or newer GPU.

```
moe_mxfp4_i8_v2_test M N K E seed [u [hexBn] | d | b [iters] | r file.bin]
```

| mode | what it checks |
|---|---|
| *(none)* | random product `M x N x K`, `E` experts, `seed`; prints max abs / max rel error and `PASS`/`FAIL` |
| `u [hexBn]` | uniform probe: `A=1, SA=1, SB=128`, every weight nibble `hexBn`; prints `C[0][0..7]`, expected `K * value` |
| `d` | dumps block (0,0,0) step-0 codes and scales and compares them against `Bn`/`SB`. Needs `M=N=128, E=1`. Backed by `mxfp4_v2_dbg()` |
| `b [iters]` | timing: reports v2 and production microseconds, TOPS and speedup (default 50 iterations) |
| `r file.bin` | replays a product captured from the live engine (`cap_*.bin`, any path), runs both paths and compares each against the reference decoded from the captured `xq`/`W`; expert ids are remapped to identity. `REPLAY_SYN=a|w|aw` replaces one side with benign synthetic data (a bisection knob) |

## Build

Through the engine's build (the `mmq` library and its flags do the work):

```sh
cmake -B build -DBUILD_TESTING=ON && cmake --build build --target moe_mxfp4_i8_v2_test
ctest --test-dir build -R moe_mxfp4_i8_v2_test --output-on-failure
```

Standalone, against the tree (needs CUDA 11 or newer; the kernel uses `cp.async` and
the int8 tensor cores, so `sm_80` or newer):

```sh
nvcc -O3 -arch=sm_80 -I include -I src/prefill \
    tests/prefill/moe_mxfp4_i8_v2.cu src/prefill/moe_mxfp4_i8_v2.cu src/prefill/moe_mxfp4_i8.cu \
    -o moe_mxfp4_i8_v2_test
```

## Run

The engine's own row-major expert shapes are gate/up `4608 x 5120` and down
`5120 x 2304`; the CPU reference is `O(M*N*K)`, so keep `M` small on the big shapes.

```sh
./moe_mxfp4_i8_v2_test 256 512 1024 2 7          # random product, expect PASS
./moe_mxfp4_i8_v2_test 128 128 1024 1 7 d        # step-0 decode dump against Bn/SB
./moe_mxfp4_i8_v2_test 512 4608 5120 6 7 u 11    # uniform probe, expect C == K * 1
./moe_mxfp4_i8_v2_test 512 4608 5120 2 7 b 200   # timing, expect ~1.3x over production
./moe_mxfp4_i8_v2_test r cap_13.bin              # replay a captured engine product
```

Expected: every correctness run ends with a line
`int8_v2 MxNxK E=e: max abs <a>  max rel <r>  PASS` (exit 0), the `b` run prints
`bench MxNxK E=e: v2 ... prod ... speedup <s>x` with `s` around 1.3 on A100, and a
replay reports worst errors of `0.0000e+00` for v2 against the reference.

The engine selects this path with `--int8-moe on` (default `off`); the test calls
`mxfp4_v2_run` directly, so it needs no flag.
