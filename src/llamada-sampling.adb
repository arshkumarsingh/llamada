with System;

with Llamada.Generic_Kernels;
with Llamada.Math;

package body Llamada.Sampling is

   use type Interfaces.C.int;
   use type Interfaces.Unsigned_32;

   function Random_U32 (State : in out Random_State)
     return Interfaces.Unsigned_32 is
   begin
      State := State xor (State / 2 ** 12);
      State := State xor (State * 2 ** 25);
      State := State xor (State / 2 ** 27);
      return Interfaces.Unsigned_32
               ((State * 16#2545_F491_4F6C_DD1D#) / 2 ** 32);
   end Random_U32;

   --  The top 24 bits, as a float32 (exactly), over 2 ** 24 (exactly).
   function Random_F32 (State : in out Random_State) return Real is
     (Real (Random_U32 (State) / 2 ** 8) / 16_777_216.0);

   --  run.c's compare: larger probabilities first.  Equal ones compare
   --  equal, and qsort leaves them in whatever order its algorithm does.
   function Compare (A, B : access constant Prob_Index)
     return Interfaces.C.int
     with Convention => C;

   function Compare (A, B : access constant Prob_Index)
     return Interfaces.C.int is
   begin
      if A.Prob > B.Prob then
         return -1;
      elsif A.Prob < B.Prob then
         return 1;
      end if;
      return 0;
   end Compare;

   type Comparator is access function (A, B : access constant Prob_Index)
     return Interfaces.C.int
     with Convention => C;

   --  The C library's own qsort, the one run.c calls.
   procedure Qsort
     (Base    : System.Address;
      Count   : Interfaces.C.size_t;
      Size    : Interfaces.C.size_t;
      Compare : Comparator)
     with Import, Convention => C, External_Name => "qsort";

   package body Over is

      package Ops is new Generic_Kernels.Vector_Ops (Index, Vector_Type);

      function Argmax (Logits : Vector_Type) return Natural is
         Best : Index'Base := Logits'First;
      begin
         for I in Logits'First + 1 .. Logits'Last loop
            --  Strictly greater, so the first of equal maxima wins.
            if Logits (I) > Logits (Best) then
               Best := I;
            end if;
         end loop;
         return Natural (Best - Logits'First);
      end Argmax;

      function Sample_Mult
        (Probabilities : Vector_Type; Coin : Real) return Natural
      is
         Cdf : Real := 0.0;
      begin
         for I in Probabilities'Range loop
            Cdf := Cdf + Probabilities (I);
            if Coin < Cdf then
               return Natural (I - Probabilities'First);
            end if;
         end loop;
         return Probabilities'Length - 1;  --  in case of rounding errors
      end Sample_Mult;

      function Sample_Top_P
        (Probabilities : Vector_Type;
         Top_P         : Real;
         Buffer        : in out Prob_Index_Array;
         Coin          : Real) return Natural
      is
         N : constant Positive := Probabilities'Length;
         B : constant Natural := Buffer'First;

         --  Smaller probabilities cannot be in the nucleus, so they are
         --  left out before sorting.
         Cutoff : constant Real := (1.0 - Top_P) / Real (N - 1);

         N0         : Natural := 0;
         Cumulative : Real := 0.0;
         Last_Idx   : Integer;
         R          : Real;
         Cdf        : Real := 0.0;
      begin
         for I in Probabilities'Range loop
            if Probabilities (I) >= Cutoff then
               Buffer (B + N0) :=
                 (Prob  => Probabilities (I),
                  Index => Interfaces.C.int (I - Probabilities'First));
               N0 := N0 + 1;
            end if;
         end loop;
         Qsort (Buffer (B)'Address, Interfaces.C.size_t (N0),
                Interfaces.C.size_t (Prob_Index'Size / System.Storage_Unit),
                Compare'Access);

         --  The nucleus ends where the running sum first exceeds Top_P (all
         --  of the candidates, if rounding keeps it from doing so).
         Last_Idx := N0 - 1;
         for I in 0 .. N0 - 1 loop
            Cumulative := Cumulative + Buffer (B + I).Prob;
            if Cumulative > Top_P then
               Last_Idx := I;
               exit;
            end if;
         end loop;

         --  Coin scaled to the nucleus's total.
         R := Coin * Cumulative;
         for I in 0 .. Last_Idx loop
            Cdf := Cdf + Buffer (B + I).Prob;
            if R < Cdf then
               return Natural (Buffer (B + I).Index);
            end if;
         end loop;
         return Natural (Buffer (B + Last_Idx).Index);  --  rounding errors
      end Sample_Top_P;

      function Sample (S : in out Sampler; Logits : in out Vector_Type)
        return Natural is
      begin
         if S.Temperature = 0.0 then
            return Argmax (Logits);
         end if;

         declare
            Overflows : Natural := 0;
         begin
            for Q in Logits'Range loop
               if Llamada.Math.Quotient_Is_Finite (Logits (Q), S.Temperature)
               then
                  Logits (Q) := Logits (Q) / S.Temperature;
               elsif Logits (Q) > 0.0 then
                  --  +infinity in run.c: it becomes softmax's max, and
                  --  infinity - infinity is NaN.
                  raise Overflow_Error with
                    "the largest logit divided by the temperature overflows"
                    & " a float";
               else
                  --  -infinity in run.c.  Below a finite max, softmax turns
                  --  it into exactly 0, and the largest negative float too
                  --  (exp of its difference with the max is 0 either way).
                  Logits (Q) := -Real'Last;
                  Overflows := Overflows + 1;
               end if;
            end loop;
            if Overflows = Logits'Length then
               --  Every one -infinity in run.c: the max is too, and NaN again.
               raise Overflow_Error with
                 "every logit divided by the temperature overflows a float";
            end if;
         end;
         Ops.Softmax (Logits);

         declare
            Coin : constant Real := Random_F32 (S.State);
         begin
            if S.Top_P <= 0.0 or else S.Top_P >= 1.0 then
               return Sample_Mult (Logits, Coin);
            end if;
            return Sample_Top_P (Logits, S.Top_P, S.Buffer.all, Coin);
         end;
      end Sample;

   end Over;

   procedure Build
     (S           : out Sampler;
      Vocab_Size  : Positive;
      Temperature : Real;
      Top_P       : Real;
      Seed        : Random_State) is
   begin
      S.Vocab_Size := Vocab_Size;
      S.Temperature := Temperature;
      S.Top_P := Top_P;
      S.State := Seed;
      S.Buffer := new Prob_Index_Array (0 .. Vocab_Size - 1);
   end Build;

end Llamada.Sampling;
