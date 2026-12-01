--  Every math function the engine calls goes through this package, so it
--  can be compared bit for bit with C's libm (llamada_dump math) and
--  swapped for an imported C function if the two ever round differently.
package Llamada.Math is

   function Sqrt (X : Real) return Real with Inline;

end Llamada.Math;
