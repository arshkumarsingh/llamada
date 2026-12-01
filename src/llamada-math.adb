with Ada.Numerics.Generic_Elementary_Functions;

package body Llamada.Math is

   package Elementary is new Ada.Numerics.Generic_Elementary_Functions (Real);

   --  IEEE 754 requires square root to be correctly rounded, so this has
   --  to agree with sqrtf; the math check proves it on real inputs.
   function Sqrt (X : Real) return Real is (Elementary.Sqrt (X));

end Llamada.Math;
