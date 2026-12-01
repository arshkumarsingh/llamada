# Working on llamada

This is a learning project. The user chose to build it **one piece at a
time**: write one piece (a kernel, a step of `forward`, a tool), explain
it, then stop for the user's review before starting the next.

- The oracle is `ref/llama2.c/run.c` (submodule, never modified). Every
  piece gets a mechanical check against it: a subcommand in
  `tools/ref_dump.c` that calls run.c's own function with the arguments
  `forward()` passes, the same subcommand in `src/llamada_dump.adb`, and
  the piece's name in `scripts/check.ps1`. Feed each kernel from the
  weights, not another kernel's output, so a failure names the kernel.
  Show the check can fail with a mutation that touches every element.
- Build Ada with `alr build`; build the C side with
  `scripts/build-ref.ps1`. Never `-Ofast` or `-ffast-math` on either side.
  Run `scripts/check.ps1` under both `alr build` and `alr build --release`.
  Development builds check contracts only because `alire.toml` sets
  `development.contracts = "Yes"`; release leaves them off. Leave `bin/`
  holding the development build. Before adding any `-march` flag, pin
  `-ffp-contract=off` on both sides: FMA contraction changes bits.
- Tensors stay on the heap: `new Matrix (bounds)`, no aggregate
  initializers, never return a tensor from a function.
- Kernels index relative to `'First`; callers will pass slices.
- Code must pass Alire's development-profile style checks (lines up to 79
  columns, 3-space indent, `--  ` comments, no explicit `in` mode).
- For token-for-token identity with `run.c`: same loop order, same
  grouping of operations, `Real` (float32) accumulators like C's `float`,
  and math functions that round like C's. All math goes through
  `Llamada.Math`; add each new function (`expf`, `powf`, `cosf`, `sinf`)
  to the `math` piece and compare it with libm bit for bit. If
  `Ada.Numerics` differs, import the C function there.
