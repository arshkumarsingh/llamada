package body Llamada.Generation is

   procedure Generate
     (W         : E.Weights;
      St        : in out E.Run_State;
      Sampler   : in out Llamada.Sampling.Sampler;
      Prompt    : Token_Array;
      Steps     : Positive;
      Emit      : not null access procedure (Prev, Next : Natural);
      Positions : out Natural)
   is
      Token : Natural := Prompt (Prompt'First);
      Next  : Natural;
      Pos   : Natural := 0;
   begin
      while Pos < Steps loop
         E.Forward (W, St, E.S.Vocab_Index (Token), E.S.Position (Pos));

         if Pos < Prompt'Length - 1 then
            --  Still inside the prompt: force its next token.
            Next := Prompt (Prompt'First + Pos + 1);
         else
            Next := E.Sampling.Sample (Sampler, St.Logits.all);
         end if;
         Pos := Pos + 1;

         --  BOS delimits sequences: the story is over.
         exit when Next = BOS;

         Emit (Token, Next);
         Token := Next;
      end loop;
      Positions := Pos;
   end Generate;

end Llamada.Generation;
