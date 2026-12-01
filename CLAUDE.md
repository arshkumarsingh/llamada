# Working on llamada

This is a learning project. The user chose to build it **one piece at a
time**: write one piece (a kernel, a step of `forward`, a tool), explain
it, then stop for the user's review before starting the next.

- The oracle is `ref/llama2.c/run.c` (submodule, never modified). Every
  piece gets a mechanical check against it, the way
  `scripts/check-loader.ps1` checks the loader. Show the check can fail.
- Build Ada with `alr build`; build the C side with
  `scripts/build-ref.ps1`. Never `-Ofast` or `-ffast-math` on either side.
- Tensors stay on the heap: `new Matrix (bounds)`, no aggregate
  initializers, never return a tensor from a function.
- Code must pass Alire's development-profile style checks (lines up to 79
  columns, 3-space indent, `--  ` comments, no explicit `in` mode).
- For token-for-token identity with `run.c`: same loop order, `Real`
  (float32) accumulators like C's `float`, and math functions that round
  like C's `sqrtf`, `expf`, `powf`, `cosf`, `sinf`. Check `Ada.Numerics`
  against them bit for bit; if they differ, import the C ones.
