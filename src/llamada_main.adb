with Ada.Command_Line;
with Ada.Exceptions;
with Ada.IO_Exceptions;
with Ada.Long_Float_Text_IO;
with Ada.Real_Time;
with Ada.Strings.Unbounded;
with Ada.Text_IO;
with Interfaces;
with Interfaces.C;
with Interfaces.C_Streams;
with System;

with Llamada;
with Llamada.Chat;
with Llamada.CUDA;
with Llamada.Device_Engine;
with Llamada.Engine;
with Llamada.Generation;
with Llamada.GPU;
with Llamada.Math;
with Llamada.Model;
with Llamada.Sampling;
with Llamada.Shapes;
with Llamada.Tokenizer;
with Llamada.Training;

--  run.c's main (), flags, defaults and validation included:
--
--    llamada <checkpoint> [-t temp] [-p topp] [-s seed] [-n steps]
--            [-i prompt] [-z tokenizer] [-m mode] [-y system prompt]
--            [--device=cpu|cuda]
--
--  Both modes: generate, and chat (Llamada.Chat), whose turns come from
--  standard input.
--
--  The model runs on the GPU where there is one (Llamada.CUDA finds
--  nvcuda.dll and a device): Device_Engine, which gives Engine.Forward's
--  bits, so the output is the same either way (on the GPU, a line on
--  stderr says so).  --device=cpu runs it on the CPU; --device=cuda on the
--  GPU or not at all.  It is llamada's own
--  flag, one argument where a flag may stand: run.c calls any flag longer
--  than two characters a usage error, so no command line run.c accepts
--  means anything else here.  Reading the prompt, the tokenizer, sampling
--  and printing stay on the CPU either way.
--
--  Arguments come through Ada.Command_Line, which on Windows gives them as
--  UTF-8, as every program gets them on Linux.  run.c on Windows gets them
--  in the ANSI code page instead ("café" as 63 61 66 E9, characters outside
--  it as '?'), so for non-ASCII prompts llamada matches run.c built to run
--  with a UTF-8 code page (bin/run_c_utf8.exe), not bin/run_c.exe.
procedure Llamada_Main is
   use Ada.Command_Line;
   use Ada.Strings.Unbounded;
   use Ada.Text_IO;
   use type Ada.Real_Time.Time;
   use type Llamada.Real;
   use type Llamada.Sampling.Random_State;

   package C renames Interfaces.C;
   subtype Real is Llamada.Real;

   --  run.c reads numbers with atof and atoi; calling the same functions
   --  keeps every odd input ("-t .5", "-n 12abc", "-t x" = 0) identical.
   --  (atof is called through Llamada.Math.Atof, for -t and -p.)
   function Atoi (S : C.char_array) return C.int
     with Import, Convention => C, External_Name => "atoi";

   --  run.c's time (NULL), for its default seed.  (time is _time64 in this
   --  C library; only the low 32 bits are used.)
   function Time (Timer : System.Address) return Interfaces.Integer_64
     with Import, Convention => C, External_Name => "_time64";

   Usage_Error : exception;
   --  Where run.c's behaviour would be undefined: refused, with a message.
   Undefined   : exception;

   procedure Usage is
   begin
      Put_Line (Standard_Error, "Usage:   llamada <checkpoint> [options]");
      Put_Line (Standard_Error, "Example: llamada model.bin -t 0 -n 256");
      Put_Line (Standard_Error, "Options:");
      Put_Line (Standard_Error,
                "  -t <float>  temperature in [0,inf], default 1.0");
      Put_Line (Standard_Error,
                "  -p <float>  p value in top-p (nucleus) sampling in [0,1]"
                & " default 0.9");
      Put_Line (Standard_Error,
                "  -s <int>    random seed, default time(NULL)");
      Put_Line (Standard_Error,
                "  -n <int>    number of steps to run for, default 256."
                & " 0 = max_seq_len");
      Put_Line (Standard_Error, "  -i <string> input prompt");
      Put_Line (Standard_Error,
                "  -z <string> optional path to custom tokenizer");
      Put_Line (Standard_Error,
                "  -m <string> mode: generate|chat, default: generate");
      Put_Line (Standard_Error,
                "  -y <string> (optional) system prompt in chat mode");
      Put_Line (Standard_Error,
                "  --device=<cpu|cuda> where the model runs, default: cuda"
                & " if there is a GPU");
      raise Usage_Error;
   end Usage;

   --  Bytes straight to C's stdout, the stream run.c's printf writes to,
   --  so the C runtime's newline translation applies the same way.
   --  (Ada.Text_IO adds its own processing, and the build's UTF-8 setting,
   --  -gnatW8, may re-encode bytes above 127.)
   procedure Write (Bytes : String) is
      use Interfaces.C_Streams;
      use type Interfaces.C_Streams.size_t;
   begin
      if Bytes'Length > 0
        and then fwrite (Bytes'Address, 1, Bytes'Length, stdout)
                 /= size_t (Bytes'Length)
      then
         raise Ada.IO_Exceptions.Device_Error with "writing stdout failed";
      end if;
      if fflush (stdout) /= 0 then
         raise Ada.IO_Exceptions.Device_Error with "flushing stdout failed";
      end if;
   end Write;

   --  run.c's defaults.
   Checkpoint_Path : Unbounded_String;
   Tokenizer_Path  : Unbounded_String := To_Unbounded_String ("tokenizer.bin");
   Temperature     : Real := 1.0;
   Top_P           : Real := 0.9;
   Seed            : Llamada.Sampling.Random_State := 0;
   Steps           : Integer := 256;
   Prompt          : Unbounded_String;
   Mode            : Unbounded_String := To_Unbounded_String ("generate");
   System_Prompt   : Unbounded_String;
   --  Whether -i and -y were given: run.c's NULL, where chat reads the
   --  prompt from standard input instead.
   Prompt_Given    : Boolean := False;
   System_Given    : Boolean := False;

   --  llamada's own: where the model runs.
   type Device_Choice is (Default, CPU, CUDA);
   Device          : Device_Choice := Default;
   Device_Flag     : constant String := "--device=";
begin
   --  run.c's argument loop: flags come in pairs, "-x value".
   if Argument_Count < 1 then
      Usage;
   end if;
   Checkpoint_Path := To_Unbounded_String (Argument (1));
   declare
      I : Positive := 2;
   begin
      while I <= Argument_Count loop
         --  --device=..., one argument where a flag may stand.
         if Argument (I)'Length >= Device_Flag'Length
           and then Argument (I) (Argument (I)'First
                                  .. Argument (I)'First + Device_Flag'Length
                                     - 1) = Device_Flag
         then
            declare
               Name : constant String :=
                 Argument (I) (Argument (I)'First + Device_Flag'Length
                               .. Argument (I)'Last);
            begin
               if Name = "cpu" then
                  Device := CPU;
               elsif Name = "cuda" then
                  Device := CUDA;
               else
                  Put_Line (Standard_Error, "unknown device: " & Name);
                  Usage;
               end if;
            end;
            I := I + 1;
         else
            if I + 1 > Argument_Count then
               Usage;  --  must have arg after flag
            end if;
            declare
               Flag  : constant String := Argument (I);
               Value : constant String := Argument (I + 1);
            begin
               --  Length first: an empty argument has no first character to
               --  test (run.c reads its terminating NUL instead).
               if Flag'Length /= 2 or else Flag (Flag'First) /= '-' then
                  Usage;
               end if;
               case Flag (Flag'First + 1) is
                  --  -t and -p go to float as in C, except that a value too
                  --  big for a float becomes the largest float rather than
                  --  an infinity, which development builds' validity checks
                  --  reject.  run.c ends up doing the same: a top-p of
                  --  either size is above 1 (so 0.9) or below 0 (so 0.9),
                  --  a temperature of either size below 0 is 0, and logits
                  --  divided by +infinity (0) or by FLT_MAX (about 1e-37)
                  --  both make every exp (x - max) exactly 1.0: equal
                  --  probabilities, bit for bit.
                  when 't' =>
                     Temperature := Llamada.Math.Atof (C.To_C (Value));
                  when 'n' => Steps := Integer (Atoi (C.To_C (Value)));
                  when 'i' =>
                     Prompt := To_Unbounded_String (Value);
                     Prompt_Given := True;
                  when 'z' => Tokenizer_Path := To_Unbounded_String (Value);
                  when 'm' => Mode := To_Unbounded_String (Value);
                  when 'p' =>
                     Top_P := Llamada.Math.Atof (C.To_C (Value));
                  --  An int into an unsigned long long: -5 is 2 ** 64 - 5.
                  when 's' =>
                     Seed := Llamada.Sampling.Random_State'Mod
                               (Atoi (C.To_C (Value)));
                  --  The system prompt: only chat mode reads it.
                  when 'y' =>
                     System_Prompt := To_Unbounded_String (Value);
                     System_Given := True;
                  when others => Usage;
               end case;
            end;
            I := I + 2;
         end if;
      end loop;
   end;

   --  run.c's validation.
   if Seed = 0 then
      Seed := Llamada.Sampling.Random_State
                (Interfaces.Unsigned_32'Mod (Time (System.Null_Address)));
   end if;
   if Temperature < 0.0 then
      Temperature := 0.0;
   end if;
   if Top_P < 0.0 or else 1.0 < Top_P then
      Top_P := 0.9;
   end if;
   if Steps < 0 then
      Steps := 0;
   end if;

   --  The header first: its Config gives every dimension of the model a
   --  type of its own (Llamada.Shapes), and the engine runs on those.
   declare
      Path : constant String := To_String (Checkpoint_Path);
      Cfg  : constant Llamada.Model.Config := Llamada.Model.Read_Config (Path);

      package Shape is new Llamada.Shapes (Cfg);
      package Engine is new Llamada.Engine (Shape);
      package Train is new Llamada.Training (Engine);
      package Device_Engine is new Llamada.Device_Engine (Engine, Train);
      package Gen is new Llamada.Generation (Engine);
      package Chat is new Llamada.Chat (Engine);

      type Text_Access is access constant String;

      W       : Engine.Weights;
      St      : Engine.Run_State;        --  on the CPU
      DW      : Train.Device_Weights;    --  on the GPU
      DS      : Device_Engine.Run_State;
      On_GPU  : Boolean := False;
      Logits  : Engine.Vocab_Ref;        --  where Forward leaves them
      Tok     : Llamada.Tokenizer.Tokenizer;
      Sampler : Llamada.Sampling.Sampler;

      Started   : Boolean := False;
      Start     : Ada.Real_Time.Time;
      Positions : Natural;

      procedure Print_Piece (Prev, Next : Natural) is
      begin
         Write (Llamada.Tokenizer.Printable
                  (Llamada.Tokenizer.Decode (Tok, Prev, Next)));
         --  Like run.c, time from the end of the first step on.
         if not Started then
            Start := Ada.Real_Time.Clock;
            Started := True;
         end if;
      end Print_Piece;

      --  run.c's forward (), on the device chosen.
      procedure Forward (Token : Shape.Vocab_Index; Pos : Shape.Position) is
      begin
         if On_GPU then
            Device_Engine.Forward (DW, DS, Token, Pos);
         else
            Engine.Forward (W, St, Token, Pos);
         end if;
      end Forward;
   begin
      Engine.Load (Path, W);
      if Steps = 0 or else Steps > Cfg.Seq_Len then
         Steps := Cfg.Seq_Len;
      end if;

      begin
         Llamada.Tokenizer.Load
           (Tok, To_String (Tokenizer_Path), Cfg.Vocab_Size);
      exception
         when Ada.IO_Exceptions.Name_Error =>
            raise Ada.IO_Exceptions.Name_Error with
              "couldn't load " & To_String (Tokenizer_Path);
      end;

      Llamada.Sampling.Build
        (Sampler, Cfg.Vocab_Size, Temperature, Top_P, Seed);

      --  The mode, where run.c looks at it: after the model, the tokenizer
      --  and the sampler.
      if Mode /= "generate" and then Mode /= "chat" then
         Put_Line (Standard_Error, "unknown mode: " & To_String (Mode));
         Usage;
      end if;
      --  chat () copies -i and -y into buffers of Chat.Prompt_Size bytes
      --  (strcpy): longer ones would overflow them.
      if Mode = "chat" then
         if Prompt_Given and then Length (Prompt) >= Chat.Prompt_Size then
            raise Undefined with
              "-i is" & Natural'Image (Length (Prompt)) & " bytes: run.c's"
              & " chat copies it into" & Natural'Image (Chat.Prompt_Size);
         end if;
         if System_Given and then Length (System_Prompt) >= Chat.Prompt_Size
         then
            raise Undefined with
              "-y is" & Natural'Image (Length (System_Prompt))
              & " bytes: run.c's chat copies it into"
              & Natural'Image (Chat.Prompt_Size);
         end if;
      end if;

      --  Where the model runs: the GPU, unless --device=cpu or there is
      --  none (then the CPU, unless --device=cuda).  The weights are
      --  copied there once; its matmuls exact, run.c's bits.
      if Device /= CPU then
         begin
            Llamada.GPU.Open;
            On_GPU := True;
         exception
            when Llamada.CUDA.No_GPU =>
               if Device = CUDA then
                  raise;
               end if;
         end;
      end if;
      if On_GPU then
         Train.Upload (W, DW, Llamada.GPU.Exact);
         Device_Engine.Allocate (DS);
         Logits := DS.Logits;
         --  Which, on stderr: stdout stays run.c's.
         Put_Line (Standard_Error,
                   "llamada: on the GPU (" & Llamada.CUDA.Device_Name & ")");
      else
         Engine.Allocate (St);
         Logits := St.Logits;
      end if;
      if Mode = "chat" then
         declare
            User : constant Text_Access :=
              (if Prompt_Given then new String'(To_String (Prompt))
               else null);
            Sys  : constant Text_Access :=
              (if System_Given then new String'(To_String (System_Prompt))
               else null);
         begin
            Chat.Chat
              (Forward'Access, Logits, Tok, Sampler, User, Sys, Steps,
               Write'Access);
         exception
            when E : Chat.No_Input =>
               raise Undefined with Ada.Exceptions.Exception_Message (E);
         end;
         return;  --  run.c's chat () reports no speed
      end if;

      declare
         Text   : constant String := To_String (Prompt);
         Tokens : Llamada.Token_Array (1 .. Text'Length + 3);
         Count  : Natural;
      begin
         --  As run.c's generate (): BOS in front, no EOS.  (Its check for
         --  an empty result cannot fire: BOS is always there.)
         Llamada.Tokenizer.Encode
           (Tok, Text, Add_BOS => True, Add_EOS => False,
            Tokens => Tokens, Count => Count);
         Gen.Generate
           (Forward'Access, Logits, Sampler, Tokens (1 .. Count), Steps,
            Print_Piece'Access, Positions);
      end;
      Write ((1 => ASCII.LF));

      --  run.c's speed report, on stderr: steps after the first, per
      --  second.
      if Positions > 1 then
         declare
            Ms : constant Long_Float := Long_Float'Floor
              (Long_Float (Ada.Real_Time.To_Duration
                             (Ada.Real_Time.Clock - Start)) * 1000.0);
         begin
            Put (Standard_Error, "achieved tok/s: ");
            if Ms = 0.0 then
               Put (Standard_Error, "inf");
            else
               Ada.Long_Float_Text_IO.Put
                 (Standard_Error, Long_Float (Positions - 1) / Ms * 1000.0,
                  Fore => 1, Aft => 6, Exp => 0);
            end if;
            New_Line (Standard_Error);
         end;
      end if;
   end;
exception
   when Usage_Error =>
      Set_Exit_Status (Failure);
   when Llamada.Sampling.Overflow_Error =>
      --  run.c's undefined behaviour here (see Llamada.Sampling).
      Put_Line
        (Standard_Error,
         "llamada: temperature too small: the largest logit divided by it"
         & " overflows a float");
      Set_Exit_Status (Failure);
   when E : Undefined
          | Llamada.Model.Format_Error
          | Llamada.Tokenizer.Format_Error
          | Ada.IO_Exceptions.Name_Error
          | Llamada.CUDA.CUDA_Error =>
      Put_Line
        (Standard_Error, "llamada: " & Ada.Exceptions.Exception_Message (E));
      Set_Exit_Status (Failure);
   when E : Llamada.CUDA.No_GPU =>
      --  Only with --device=cuda: otherwise the CPU runs the model.
      Put_Line
        (Standard_Error,
         "llamada: no GPU: " & Ada.Exceptions.Exception_Message (E));
      Set_Exit_Status (Failure);
end Llamada_Main;
