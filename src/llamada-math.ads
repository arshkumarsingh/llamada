--  Every math function the engine calls goes through this package, so it
--  can be compared bit for bit with C's libm (llamada_dump math) and
--  swapped for an imported C function if the two ever round differently.
--
--  For SPARK, the contracts below are what the kernels' proofs assume of
--  these functions: the body is not SPARK (it wraps libm and lets
--  infinities pass), so GNATprove trusts them.  They hold for C's libm on
--  finite inputs, and development builds check every one of them on every
--  call.
with Interfaces.C;

package Llamada.Math
  with SPARK_Mode
is

   function Sqrt (X : Real) return Real
     with Inline,
          Pre  => X >= 0.0,
          Post => Sqrt'Result >= 0.0
                  and then (if X > 0.0 then Sqrt'Result > 0.0)
                  and then (if X >= 1.0 then Sqrt'Result >= 1.0)
                  --  the largest float's root is about 1.84e19
                  and then Sqrt'Result <= 2.0E19;

   --  Not used by SPARK code: exp overflows to infinity above about 88.72.
   function Exp (X : Real) return Real with Inline;

   --  X ** Y, on RoPE's domain (10000 ** (head_dim / head_size)).
   function Pow (X, Y : Real) return Real
     with Inline,
          Pre  => X >= 1.0 and then Y in 0.0 .. 1.0,
          Post => Pow'Result in 1.0 .. X;

   --  RoPE's angle for one pair, as forward () computes it: pos * freq,
   --  freq = 1.0f / powf (10000.0f, head_dim / (float) head_size).  Kept
   --  whole here, so the kernels' proofs need not reason about float
   --  rounding: freq is in (0, 1], so the angle is in [0, Pos].
   function Rope_Angle (Pos, Head_Dim, Head_Size : Natural) return Real
     with Inline,
          Pre  => Head_Dim < Head_Size and then Pos <= Max_Length,
          Post => Rope_Angle'Result in 0.0 .. Real (Pos);

   function Cos (X : Real) return Real
     with Inline, Post => Cos'Result in -1.0 .. 1.0;
   function Sin (X : Real) return Real
     with Inline, Post => Sin'Result in -1.0 .. 1.0;

   --  The logistic sigmoid 1 / (1 + exp (-X)), computed exactly as the
   --  sub-expression in run.c's SwiGLU.  For X below about -88.72,
   --  exp (-X) is +infinity and the result is 0.0, as in C; the infinity
   --  stays inside this package (see the body).
   function Sigmoid (X : Real) return Real
     with Inline, Post => Sigmoid'Result in 0.0 .. 1.0;

   --  exp (X - Y), softmax's expf (x[i] - max_val).  When the subtraction
   --  overflows to -infinity (sampling at a tiny temperature, where X is a
   --  huge negative logit and Y a huge positive one), the result is 0.0,
   --  as in C; the infinity stays inside this package.
   function Exp_Of_Difference (X, Y : Real) return Real
     with Inline,
          Post => (if X <= Y then Exp_Of_Difference'Result in 0.0 .. 1.0)
                  and then (if X = Y then Exp_Of_Difference'Result = 1.0);

   --  The natural logarithm, logf: the loss's log of a sum of
   --  exponentials, which is at least 1.
   function Log (X : Real) return Real
     with Inline,
          Pre  => X > 0.0,
          Post => (if X >= 1.0 then Log'Result >= 0.0)
                  and then (if X <= 1.0 then Log'Result <= 0.0)
                  and then Log'Result < X;

   --  C's conversion of a double to float, (float) X, except that where C
   --  gives an infinity (X at or beyond FLT_MAX plus half an ulp) this
   --  gives the largest float of the same sign.  For -t and -p, read with
   --  atof, that changes nothing run.c does (see llamada_main.adb).
   function To_Real (X : Interfaces.C.double) return Real with Inline;

   --  To_Real (atof (S)), C's atof called here so that an infinite double
   --  (atof ("1e999")) never crosses a validity-checked boundary.
   function Atof (S : Interfaces.C.char_array) return Real;

   --  Whether X / Y, divided in float as C divides, is finite.
   function Quotient_Is_Finite (X, Y : Real) return Boolean with Inline;

   --  C's pow and cos in double, for the optimizer's scalars, which
   --  train.py and torch.optim.AdamW compute in Python doubles: AdamW's
   --  bias corrections (beta ** step, and ** 0.5) and the cosine
   --  learning-rate schedule.  Not used by SPARK code.
   function Long_Pow (X, Y : Long_Float) return Long_Float with Inline;
   function Long_Cos (X : Long_Float) return Long_Float with Inline;

   --  C's sqrt in double, for gradient clipping's norm.
   function Long_Sqrt (X : Long_Float) return Long_Float with Inline;

end Llamada.Math;
