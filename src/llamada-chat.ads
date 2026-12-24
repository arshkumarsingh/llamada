with Llamada.Engine;
with Llamada.Sampling;
with Llamada.Tokenizer;

--  run.c's chat loop (chat ()), statement for statement, on one model's
--  typed engine and the caller's forward pass (Engine.Forward, or
--  Device_Engine.Forward on the GPU).  Its turns come from standard input
--  through C's own fgets, so that a line reads as run.c reads it (511
--  bytes at most a read, the C runtime's newline translation, Ctrl-Z as
--  the end in text mode); its output goes to Write.  scripts/check.ps1,
--  piece "text", gives both programs the same input and compares what
--  they print.
--
--  Unlike generate (), chat () samples at every step, the prompt's
--  included, so a seeded run draws as many random numbers as positions.
generic
   with package E is new Llamada.Engine (<>);
package Llamada.Chat is

   use type E.Vocab_Ref;

   --  run.c's prompt buffers: a prompt of Prompt_Size bytes or more
   --  overflows them (strcpy), so is refused before Chat.
   Prompt_Size : constant := 512;

   --  The input ended before the first prompt run.c reads from it: run.c
   --  would go on with a buffer it never set, which is undefined.
   No_Input : exception;

   --  run.c's chat (): User_Prompt and System_Prompt are -i's and -y's, or
   --  null where they weren't given (run.c's NULL: the prompt is read from
   --  standard input instead).  Forward (Token, Pos) runs Token at Pos and
   --  leaves the next-token logits in Logits.  Raises No_Input as above.
   procedure Chat
     (Forward       : not null access procedure
                        (Token : E.S.Vocab_Index; Pos : E.S.Position);
      Logits        : E.Vocab_Ref;
      Tok           : Llamada.Tokenizer.Tokenizer;
      Sampler       : in out Llamada.Sampling.Sampler;
      User_Prompt   : access constant String;
      System_Prompt : access constant String;
      Steps         : Positive;
      Write         : not null access procedure (Bytes : String))
     with Pre => Logits /= null
                 and then Llamada.Sampling.Vocab_Size (Sampler)
                          = E.S.Cfg.Vocab_Size
                 and then Llamada.Tokenizer.Vocab_Size (Tok)
                          = E.S.Cfg.Vocab_Size
                 and then Steps <= E.S.Cfg.Seq_Len
                 and then (User_Prompt = null
                           or else User_Prompt'Length < Prompt_Size)
                 and then (System_Prompt = null
                           or else System_Prompt'Length < Prompt_Size);

end Llamada.Chat;
