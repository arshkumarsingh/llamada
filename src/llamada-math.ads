--  Every math function the engine calls goes through this package, so it
--  can be compared bit for bit with C's libm (llamada_dump math) and
--  swapped for an imported C function if the two ever round differently.
with Interfaces.C;

package Llamada.Math is

   function Sqrt (X : Real) return Real with Inline;
   function Exp (X : Real) return Real with Inline;
   function Pow (X, Y : Real) return Real with Inline;  --  X ** Y
   function Cos (X : Real) return Real with Inline;
   function Sin (X : Real) return Real with Inline;

   --  The logistic sigmoid 1 / (1 + exp (-X)), computed exactly as the
   --  sub-expression in run.c's SwiGLU.  For X below about -88.72,
   --  exp (-X) is +infinity and the result is 0.0, as in C; the infinity
   --  stays inside this package (see the body).
   function Sigmoid (X : Real) return Real with Inline;

   --  exp (X - Y), softmax's expf (x[i] - max_val).  When the subtraction
   --  overflows to -infinity (sampling at a tiny temperature, where X is a
   --  huge negative logit and Y a huge positive one), the result is 0.0,
   --  as in C; the infinity stays inside this package.
   function Exp_Of_Difference (X, Y : Real) return Real with Inline;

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

end Llamada.Math;
