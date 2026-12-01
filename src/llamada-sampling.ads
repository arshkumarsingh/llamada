--  Choosing the next token from the logits, as run.c's sample ().
--
--  For now only temperature 0, where sample () is just sample_argmax.
--  Temperature, top-p and run.c's random number generator arrive in
--  milestone 4 and go here.
package Llamada.Sampling is

   --  run.c's sample_argmax: the offset of the largest logit, the first
   --  one if several tie.
   function Argmax (Logits : Vector) return Natural
     with Pre  => Logits'Length > 0,
          Post => Argmax'Result < Logits'Length;

end Llamada.Sampling;
