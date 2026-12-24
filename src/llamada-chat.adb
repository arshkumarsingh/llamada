with Interfaces.C;
with Interfaces.C_Streams;
with System;

package body Llamada.Chat is

   package C renames Interfaces.C;
   use type C.char;
   use type C.size_t;
   use type System.Address;

   --  C's fgets on C's stdin, as run.c's read_stdin calls it.
   function fgets
     (S : System.Address; N : C.int; Stream : Interfaces.C_Streams.FILEs)
      return System.Address
     with Import, Convention => C, External_Name => "fgets";

   --  One of run.c's prompt buffers, a C string, and whether anything was
   --  ever put in it (run.c's start out uninitialized).
   type Buffer is record
      Bytes : C.char_array (0 .. Prompt_Size - 1) := (others => C.nul);
      Set   : Boolean := False;
   end record;

   --  strlen.
   function Length (B : Buffer) return Natural is
   begin
      for I in B.Bytes'Range loop
         if B.Bytes (I) = C.nul then
            return Natural (I);
         end if;
      end loop;
      return Prompt_Size;  --  never: fgets and Copy end it with a NUL
   end Length;

   --  The C string, as bytes.
   function Text (B : Buffer) return String is
      R : String (1 .. Length (B));
   begin
      for I in R'Range loop
         R (I) := Character'Val (C.char'Pos (B.Bytes (C.size_t (I - 1))));
      end loop;
      return R;
   end Text;

   --  strcpy, From being shorter than the buffer.
   procedure Copy (From : String; B : in out Buffer) is
   begin
      for I in From'Range loop
         B.Bytes (C.size_t (I - From'First)) :=
           C.char'Val (Character'Pos (From (I)));
      end loop;
      B.Bytes (C.size_t (From'Length)) := C.nul;
      B.Set := True;
   end Copy;

   --  run.c's read_stdin: the guide, then a line, up to but not including
   --  its newline.  At the end of the input B keeps what it held, which
   --  run.c goes on with; if it never held anything, that is undefined.
   procedure Read_Stdin
     (Guide : String;
      B     : in out Buffer;
      What  : String;
      Write : not null access procedure (Bytes : String)) is
   begin
      Write (Guide);
      if fgets (B.Bytes'Address, Prompt_Size, Interfaces.C_Streams.stdin)
         /= System.Null_Address
      then
         B.Set := True;
         declare
            Len : constant Natural := Length (B);
         begin
            if Len > 0 and then B.Bytes (C.size_t (Len - 1)) = C.char'Val (10)
            then
               B.Bytes (C.size_t (Len - 1)) := C.nul;
            end if;
         end;
      elsif not B.Set then
         raise No_Input with
           "standard input ended before the " & What & " prompt (run.c would"
           & " go on with its buffer uninitialized)";
      end if;
   end Read_Stdin;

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
   is
      LF : constant Character := ASCII.LF;

      System_Buffer, User_Buffer : Buffer;
      Prompt_Tokens     : Token_Array (1 .. 1152);  --  run.c's
      Num_Prompt_Tokens : Natural := 0;
      User_Idx  : Natural := 0;
      User_Turn : Boolean := True;   --  the user starts
      Next      : Natural := 0;      --  the next token, once sampled
      Token     : Natural;           --  the token to run
      Pos       : Natural := 0;
   begin
      while Pos < Steps loop
         --  The user's turn to contribute tokens to the dialog.
         if User_Turn then
            --  At position 0, the system prompt: -y's, or from stdin.
            if Pos = 0 then
               if System_Prompt = null then
                  Read_Stdin ("Enter system prompt (optional): ",
                              System_Buffer, "system", Write);
               else
                  Copy (System_Prompt.all, System_Buffer);
               end if;
            end if;
            --  The user prompt: -i's at position 0, else from stdin.
            if Pos = 0 and then User_Prompt /= null then
               Copy (User_Prompt.all, User_Buffer);
            else
               Read_Stdin ("User: ", User_Buffer, "user", Write);
            end if;
            --  Rendered into the Llama 2 Chat schema, and encoded.
            declare
               Rendered : constant String :=
                 (if Pos = 0 and then Length (System_Buffer) > 0
                  then "[INST] <<SYS>>" & LF & Text (System_Buffer) & LF
                       & "<</SYS>>" & LF & LF & Text (User_Buffer)
                       & " [/INST]"
                  else "[INST] " & Text (User_Buffer) & " [/INST]");
            begin
               Llamada.Tokenizer.Encode
                 (Tok, Rendered, Add_BOS => True, Add_EOS => False,
                  Tokens => Prompt_Tokens (1 .. Rendered'Length + 3),
                  Count  => Num_Prompt_Tokens);
            end;
            User_Idx := 0;
            User_Turn := False;
            Write ("Assistant: ");
         end if;

         --  The token to run: the prompt's next, forced, or else the one
         --  sampled last.
         if User_Idx < Num_Prompt_Tokens then
            User_Idx := User_Idx + 1;
            Token := Prompt_Tokens (User_Idx);
         else
            Token := Next;
         end if;
         --  EOS ends the assistant's turn (after this step).
         if Token = EOS then
            User_Turn := True;
         end if;

         Forward (E.S.Vocab_Index (Token), E.S.Position (Pos));
         Next := E.Sampling.Sample (Sampler, Logits.all);
         Pos := Pos + 1;

         --  The assistant is responding: print its output.
         if User_Idx >= Num_Prompt_Tokens and then Next /= EOS then
            Write (Llamada.Tokenizer.Printable
                     (Llamada.Tokenizer.Decode (Tok, Token, Next)));
         end if;
         if Next = EOS then
            Write ((1 => LF));
         end if;
      end loop;
      Write ((1 => LF));
   end Chat;

end Llamada.Chat;
