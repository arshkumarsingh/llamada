with Interfaces;
with Interfaces.C;

--  Choosing the next token from the logits, as run.c's sampler does:
--  greedy at temperature 0; otherwise the logits divided by the
--  temperature, softmax, and one random coin, spent either on the whole
--  distribution or on its top-p nucleus.
--
--  The functions on logits are in the generic Over, so the engine can
--  pass its typed Vocab_Array (Llamada.Engine) and the dumps an untyped
--  Vector (Llamada.Sampling.Untyped).
package Llamada.Sampling is

   --  run.c's random number generator, xorshift64*, on a 64-bit modular
   --  type: division by 2 ** K shifts right, and multiplication by 2 ** K
   --  shifts left with the overflow wrapping away, as C's unsigned long
   --  long does.  A state of 0 stays 0 (run.c never seeds with 0).
   type Random_State is mod 2 ** 64;

   --  random_u32: advance State, return 32 random bits.
   function Random_U32 (State : in out Random_State)
     return Interfaces.Unsigned_32;

   --  random_f32: advance State, return a float32 in [0, 1) with 24
   --  random bits.
   function Random_F32 (State : in out Random_State) return Real
     with Post => Random_F32'Result >= 0.0 and then Random_F32'Result < 1.0;

   --  run.c's ProbIndex, laid out as C lays it out: sample_topp hands an
   --  array of them to the C library's qsort.
   type Prob_Index is record
      Prob  : Real;
      Index : Interfaces.C.int;
   end record
     with Convention => C;
   for Prob_Index use record
      Prob  at 0 range 0 .. 31;
      Index at 4 range 0 .. 31;
   end record;
   for Prob_Index'Size use 64;

   type Prob_Index_Array is array (Natural range <>) of aliased Prob_Index
     with Convention => C;
   type Prob_Index_Access is access Prob_Index_Array;

   --  run.c's Sampler.
   type Sampler is limited private;

   --  run.c's build_sampler.  Seed is the generator's starting state.
   procedure Build
     (S           : out Sampler;
      Vocab_Size  : Positive;
      Temperature : Real;
      Top_P       : Real;
      Seed        : Random_State);

   function Vocab_Size (S : Sampler) return Natural;

   --  Raised by Sample when the largest logit divided by the temperature
   --  overflows a float (or every one overflows).  run.c's softmax then
   --  computes infinity - infinity and every probability is NaN, after
   --  which sample_topp reads before its buffer (a crash, in practice) and
   --  sample_mult returns the last token every time.  Negative logits
   --  alone overflowing is fine: softmax makes them 0, here as in run.c.
   Overflow_Error : exception;

   --  The functions on logits and probabilities, over any vector type.
   --  Results are offsets from 'First: token ids, for a vocabulary-sized
   --  vector starting at 0.
   generic
      type Index is range <>;
      type Vector_Type is array (Index range <>) of Real;
   package Over is

      --  run.c's sample_argmax: the offset of the largest logit, the first
      --  one if several tie.
      function Argmax (Logits : Vector_Type) return Natural
        with Pre  => Logits'Length > 0,
             Post => Argmax'Result < Logits'Length;

      --  run.c's sample_mult: the offset of the first element at which the
      --  running sum exceeds Coin, or the last offset if rounding keeps
      --  the sum from ever doing so.
      function Sample_Mult
        (Probabilities : Vector_Type; Coin : Real) return Natural
        with Pre  => Probabilities'Length > 0,
             Post => Sample_Mult'Result < Probabilities'Length;

      --  run.c's sample_topp: of the probabilities at least (1 - Top_P) /
      --  (n - 1), sorted largest first by the C library's qsort (so equal
      --  probabilities come out in exactly run.c's order), keep the
      --  shortest prefix whose sum exceeds Top_P and pick from it with
      --  Coin.  Buffer is the scratch space (run.c's probindex).
      --
      --  If no probability reaches the cutoff (Top_P below 1 / n and a
      --  near-uniform distribution), run.c reads before its buffer; here
      --  an index check fails instead.
      function Sample_Top_P
        (Probabilities : Vector_Type;
         Top_P         : Real;
         Buffer        : in out Prob_Index_Array;
         Coin          : Real) return Natural
        with Pre  => Probabilities'Length >= 2
                     and then Buffer'Length >= Probabilities'Length,
             Post => Sample_Top_P'Result < Probabilities'Length;

      --  run.c's sample: the next token for Logits.  Above temperature 0,
      --  Logits is overwritten with the probabilities, as in run.c, and
      --  the generator advances by one coin.
      function Sample (S : in out Sampler; Logits : in out Vector_Type)
        return Natural
        with Pre  => Logits'Length = Vocab_Size (S)
                     and then Vocab_Size (S) >= 2,
             Post => Sample'Result < Logits'Length;

   end Over;

private

   type Sampler is limited record
      Vocab_Size  : Natural := 0;
      Temperature : Real := 0.0;
      Top_P       : Real := 0.0;
      State       : Random_State := 0;
      Buffer      : Prob_Index_Access;
   end record;

   function Vocab_Size (S : Sampler) return Natural is (S.Vocab_Size);

end Llamada.Sampling;
