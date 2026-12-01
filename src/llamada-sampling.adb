package body Llamada.Sampling is

   function Argmax (Logits : Vector) return Natural is
      Best : Natural := Logits'First;
   begin
      for I in Logits'First + 1 .. Logits'Last loop
         --  Strictly greater, so the first of equal maxima wins.
         if Logits (I) > Logits (Best) then
            Best := I;
         end if;
      end loop;
      return Best - Logits'First;
   end Argmax;

end Llamada.Sampling;
