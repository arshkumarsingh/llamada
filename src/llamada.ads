with Interfaces;

--  Root of the llamada crate: a Llama-style transformer engine in Ada,
--  ported from Andrej Karpathy's llama2.c (run.c).
package Llamada is

   --  Checkpoints store little-endian IEEE-754 binary32 values and run.c
   --  computes in C float, so every tensor element is one of these.
   --  A derived type (not a subtype), so its operators are declared here
   --  and visible in every child package without "use Interfaces".
   type Real is new Interfaces.IEEE_Float_32;

   type Vector is array (Natural range <>) of Real;

   --  Row-major, exactly like the checkpoint: M (Row, Col) is element
   --  Row * Cols + Col of the flat C array.  Rows are the output side of a
   --  matmul and columns the input side, so W (D, N) maps N inputs to D
   --  outputs, as in run.c's matmul (xout, x, w, n, d).
   type Matrix is array (Natural range <>, Natural range <>) of Real;

   type Vector_Access is access Vector;
   type Matrix_Access is access Matrix;

   --  Token ids, as the tokenizer produces them and generation consumes
   --  them.
   type Token_Array is array (Positive range <>) of Natural;

   --  Beginning of sequence.  Encoding puts it in front of every prompt,
   --  decoding drops the leading space of the piece after it, and run.c
   --  ends generation as soon as the model predicts it again.
   BOS : constant := 1;

   --  End of sequence.  Encoding can append it; it stops nothing.
   EOS : constant := 2;

   --  No dimension of a model comes near this.  Read_Config refuses a
   --  header with a longer one, and the kernels' preconditions bound every
   --  length by it: that is what lets the prover show that no index
   --  arithmetic overflows.
   Max_Length : constant := 2 ** 24;

end Llamada;
