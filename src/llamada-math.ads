--  Every math function the engine calls goes through this package, so it
--  can be compared bit for bit with C's libm (llamada_dump math) and
--  swapped for an imported C function if the two ever round differently.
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

end Llamada.Math;
