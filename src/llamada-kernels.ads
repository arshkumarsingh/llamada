--  The numeric building blocks of the forward pass, each a line-for-line
--  port of the function of the same name in run.c.  To match run.c bit for
--  bit they keep its loop order and accumulate in Real, as C does in float.
--
--  Arrays may have any bounds (a KV-cache row, one head's span), so the
--  bodies index relative to 'First.  The preconditions are the shape rules
--  C leaves to the caller.
package Llamada.Kernels is

   --  run.c's rmsnorm:
   --    O := Weight * (X / sqrt (mean (X ** 2) + 1.0E-5))
   procedure RMS_Norm (O : out Vector; X : Vector; Weight : Vector)
     with Pre => O'Length = X'Length and then Weight'Length = X'Length;

   --  The same, in place, for run.c's final rmsnorm (x, x, ...).  A
   --  separate procedure, because passing one array as both O and X would
   --  rely on how the compiler chooses to pass parameters.
   procedure RMS_Norm (X : in out Vector; Weight : Vector)
     with Pre => Weight'Length = X'Length;

   --  run.c's matmul: Xout := W * X, where W (D, N) maps N inputs to D
   --  outputs.  C passes n and d separately; here they are W's bounds.
   procedure Matmul (Xout : out Vector; X : Vector; W : Matrix)
     with Pre => W'Length (1) = Xout'Length and then W'Length (2) = X'Length;

   --  run.c's softmax, in place: X := exp (X - max X) / sum.  Subtracting
   --  the maximum first keeps every exponent <= 0, so nothing overflows.
   procedure Softmax (X : in out Vector)
     with Pre => X'Length > 0;

   --  Rotary position embedding, as forward () in run.c does it inline:
   --  each pair (I, I + 1) of Q and K turns by the angle
   --    Pos * 10000 ** (-(I mod Head_Size) / Head_Size)
   --  so pairs early in a head spin fast with position and late ones
   --  slowly.  K may be shorter than Q (fewer key/value heads, as in
   --  multi-query attention); Q's remaining pairs are then rotated alone.
   procedure Rope
     (Q, K      : in out Vector;
      Pos       : Natural;
      Head_Size : Positive)
     with Pre => Head_Size mod 2 = 0
                 and then Q'Length mod Head_Size = 0
                 and then K'Length mod Head_Size = 0
                 and then K'Length <= Q'Length;

end Llamada.Kernels;
