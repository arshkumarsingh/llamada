package body Llamada.Generation is

   procedure Generate
     (CP        : Llamada.Model.Checkpoint;
      S         : in out Llamada.Transformer.Run_State;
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
         Llamada.Transformer.Forward (CP, S, Token, Pos);

         if Pos < Prompt'Length - 1 then
            --  Still inside the prompt: force its next token.
            Next := Prompt (Prompt'First + Pos + 1);
         else
            Next := Llamada.Sampling.Sample (Sampler, S.Logits.all);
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
