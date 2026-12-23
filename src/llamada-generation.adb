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
      --  Engine.Forward, which leaves the logits in St.Logits.
      procedure Forward (Token : E.S.Vocab_Index; Pos : E.S.Position) is
      begin
         E.Forward (W, St, Token, Pos);
      end Forward;
   begin
      Generate
        (Forward'Access, St.Logits, Sampler, Prompt, Steps, Emit, Positions);
   end Generate;

   procedure Generate
     (Forward   : not null access procedure
                    (Token : E.S.Vocab_Index; Pos : E.S.Position);
      Logits    : E.Vocab_Ref;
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
         Forward (E.S.Vocab_Index (Token), E.S.Position (Pos));

         if Pos < Prompt'Length - 1 then
            --  Still inside the prompt: force its next token.
            Next := Prompt (Prompt'First + Pos + 1);
         else
            Next := E.Sampling.Sample (Sampler, Logits.all);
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
