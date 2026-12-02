with Llamada.Model;
with Llamada.Sampling;
with Llamada.Transformer;

--  run.c's generation loop (generate ()), at the level of token ids.
--  Turning tokens into text is the caller's business, through Emit.
package Llamada.Generation is

   --  Run Prompt's first token at position 0, force the rest of the
   --  prompt one position at a time, then let Sampler choose each next
   --  token (it draws no random numbers while the prompt is forced).
   --  Stops after Steps positions, or as soon as the next token is BOS.
   --
   --  Emit (Prev, Next) is called for every token run.c would print,
   --  forced prompt tokens included.  Prev is the token before it, which
   --  decoding needs.  Positions is how many positions ran (run.c's pos
   --  at the end of the loop).
   procedure Generate
     (CP        : Llamada.Model.Checkpoint;
      S         : in out Llamada.Transformer.Run_State;
      Sampler   : in out Llamada.Sampling.Sampler;
      Prompt    : Token_Array;
      Steps     : Positive;
      Emit      : not null access procedure (Prev, Next : Natural);
      Positions : out Natural)
     with Pre => S.X /= null
                 and then Llamada.Sampling.Vocab_Size (Sampler)
                          = CP.Cfg.Vocab_Size
                 and then Prompt'Length >= 1
                 and then Steps <= CP.Cfg.Seq_Len
                 and then (for all T of Prompt => T < CP.Cfg.Vocab_Size);

end Llamada.Generation;
