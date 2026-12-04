with Ada.Numerics.Generic_Elementary_Functions;

package body Llamada.Math
  with SPARK_Mode => Off
is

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

   function Rope_Angle (Pos, Head_Dim, Head_Size : Natural) return Real is
     (Real (Pos)
      * (1.0 / Pow (10_000.0, Real (Head_Dim) / Real (Head_Size))));

   function Sin (X : Real) return Real is (Elementary.Sin (X));

   function Sigmoid (X : Real) return Real is (1.0 / (1.0 + Exp (-X)));

   function Exp_Of_Difference (X, Y : Real) return Real is (Exp (X - Y));

   function Log (X : Real) return Real is (Elementary.Log (X));

   use type Interfaces.C.double;

   --  FLT_MAX is (2 - 2 ** (-23)) * 2 ** 127; half an ulp above it, a
   --  double rounds to infinity as a float (and anything below rounds to
   --  FLT_MAX or less).
   Float_Overflow : constant Interfaces.C.double := 2.0 ** 128 - 2.0 ** 103;

   function To_Real (X : Interfaces.C.double) return Real is
     (if X >= Float_Overflow then Real'Last
      elsif X <= -Float_Overflow then -Real'Last
      else Real (X));

   function C_Pow (X, Y : Long_Float) return Long_Float
     with Import, Convention => C, External_Name => "pow";

   function Long_Pow (X, Y : Long_Float) return Long_Float is (C_Pow (X, Y));

   function C_Long_Cos (X : Long_Float) return Long_Float
     with Import, Convention => C, External_Name => "cos";

   function Long_Cos (X : Long_Float) return Long_Float is (C_Long_Cos (X));

   function C_Long_Sqrt (X : Long_Float) return Long_Float
     with Import, Convention => C, External_Name => "sqrt";

   function Long_Sqrt (X : Long_Float) return Long_Float is
     (C_Long_Sqrt (X));

   function C_Atof (S : Interfaces.C.char_array) return Interfaces.C.double
     with Import, Convention => C, External_Name => "atof";

   function Atof (S : Interfaces.C.char_array) return Real is
     (To_Real (C_Atof (S)));

   --  The division may give an infinity (or a NaN) here, where validity
   --  checks are off; only the answer leaves.
   function Quotient_Is_Finite (X, Y : Real) return Boolean is
     (abs (X / Y) <= Real'Last);

end Llamada.Math;
