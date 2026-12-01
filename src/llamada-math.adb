with Ada.Numerics.Generic_Elementary_Functions;

package body Llamada.Math is

   --  These wrap libm, and IEEE special values are legitimate results:
   --  exp (88.75) is +infinity in C, and Sigmoid relies on it.  Development
   --  builds check float validity (-gnatVa), which treats infinity as
   --  invalid data and raises, so the checks are off in this package.
   --  Callers keep them: a NaN or infinity that comes out of here into a
   --  kernel still raises there, which is why Sigmoid lives here and not
   --  inline in SwiGLU.
   pragma Validity_Checks (Off);

   package Elementary is new Ada.Numerics.Generic_Elementary_Functions (Real);

   --  IEEE 754 requires square root to be correctly rounded, so this has
   --  to agree with sqrtf; the math check proves it on real inputs.
   function Sqrt (X : Real) return Real is (Elementary.Sqrt (X));

   function Exp (X : Real) return Real is (Elementary.Exp (X));

   function Pow (X, Y : Real) return Real is (Elementary."**" (X, Y));

   --  Not Elementary.Cos: GNAT's returns exactly 1.0 whenever |X| is
   --  below sqrt (Float epsilon), about 3.45e-4, but cosf already gives
   --  the float just below 1.0 (16#3F7FFFFF#) from about 2.44e-4.  RoPE
   --  lands in that gap (position 1, head_dim 42 of 48: 3.2e-4), so call
   --  C's cosf directly, the function GNAT's own version wraps.
   function C_Cos (X : Real) return Real
     with Import, Convention => C, External_Name => "cosf";

   function Cos (X : Real) return Real is (C_Cos (X));

   function Sin (X : Real) return Real is (Elementary.Sin (X));

   function Sigmoid (X : Real) return Real is (1.0 / (1.0 + Exp (-X)));

end Llamada.Math;
